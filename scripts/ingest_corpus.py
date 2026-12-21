from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from clinical_harness.db.connection import get_connection
from clinical_harness.rag.embedder import BedrockEmbedder

PUBMED_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
DEFAULT_TOPICS = [
    "warfarin NSAID bleeding interaction clinical guideline",
    "metformin chronic kidney disease dosing eGFR",
    "community acquired pneumonia amoxicillin outpatient therapy",
    "atrial fibrillation anticoagulation hypertension management",
]


class RawArticle(BaseModel):
    source_id: str
    title: str
    abstract: str
    journal: str = "Open Medical Corpus"
    pub_year: int = 2024


def fetch_pubmed_articles(limit: int) -> list[RawArticle]:
    per_topic = max(2, limit // len(DEFAULT_TOPICS) + 1)
    pmids: list[str] = []
    with httpx.Client(timeout=20.0) as client:
        for topic in DEFAULT_TOPICS:
            res = client.get(
                PUBMED_ESEARCH,
                params={"db": "pubmed", "term": topic, "retmax": per_topic, "retmode": "json"},
            )
            res.raise_for_status()
            ids: list[str] = res.json()["esearchresult"]["idlist"]
            pmids.extend(ids)

        unique_ids = list(dict.fromkeys(pmids))[:limit]
        if not unique_ids:
            return []

        xml_res = client.get(
            PUBMED_EFETCH,
            params={"db": "pubmed", "id": ",".join(unique_ids), "retmode": "xml"},
        )
        xml_res.raise_for_status()

    root = ET.fromstring(xml_res.text)
    articles: list[RawArticle] = []
    for node in root.findall(".//PubmedArticle"):
        pmid = node.findtext(".//MedlineCitation/PMID", default="").strip()
        title_el = node.find(".//ArticleTitle")
        title = "".join(title_el.itertext()).strip() if title_el is not None else ""
        abstract_parts = [
            "".join(part.itertext()).strip()
            for part in node.findall(".//Abstract/AbstractText")
        ]
        abstract = " ".join(part for part in abstract_parts if part)
        journal = node.findtext(".//Journal/Title", default="PubMed").strip()
        year_text = node.findtext(".//JournalIssue/PubDate/Year", default="2024").strip()
        pub_year = int(year_text) if year_text.isdigit() else 2024
        if pmid and title and abstract:
            articles.append(
                RawArticle(
                    source_id=f"PMID:{pmid}",
                    title=title[:300],
                    abstract=abstract[:2000],
                    journal=journal[:200],
                    pub_year=pub_year,
                )
            )
    return articles


def load_local_file(path: Path, limit: int) -> list[RawArticle]:
    articles: list[RawArticle] = []
    if path.suffix.lower() == ".json":
        rows: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
        for idx, row in enumerate(rows[:limit], start=1):
            title = str(row.get("title") or f"Article {idx}").strip()
            abstract = str(row.get("abstract") or row.get("text") or "").strip()
            if abstract:
                articles.append(
                    RawArticle(
                        source_id=str(row.get("source_id") or f"LOCAL:{idx}"),
                        title=title[:300],
                        abstract=abstract[:2000],
                        journal=str(row.get("journal") or "Local Dataset"),
                        pub_year=int(row.get("pub_year") or 2024),
                    )
                )
        return articles

    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader, start=1):
            if len(articles) >= limit:
                break
            title = (row.get("title") or row.get("Title") or f"Article {idx}").strip()
            abstract = (
                row.get("abstract") or row.get("Abstract") or row.get("text") or ""
            ).strip()
            if abstract:
                raw_source = row.get("source_id") or row.get("id") or f"KAGGLE:{idx}"
                raw_year = row.get("pub_year") or ""
                articles.append(
                    RawArticle(
                        source_id=raw_source.strip(),
                        title=title[:300],
                        abstract=abstract[:2000],
                        journal=(row.get("journal") or "Kaggle Corpus").strip(),
                        pub_year=int(raw_year) if raw_year.isdigit() else 2024,
                    )
                )
    return articles


def store_articles(articles: list[RawArticle]) -> int:
    embedder = BedrockEmbedder()
    stored = 0
    with get_connection() as conn:
        for article in articles:
            vector = embedder.embed_text(f"{article.title}\n\n{article.abstract}")
            conn.execute(
                """
                INSERT INTO medical_articles
                    (source_id, title, abstract, journal, pub_year, embedding)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (source_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    abstract = EXCLUDED.abstract,
                    journal = EXCLUDED.journal,
                    pub_year = EXCLUDED.pub_year,
                    embedding = EXCLUDED.embedding
                """,
                (
                    article.source_id,
                    article.title,
                    article.abstract,
                    article.journal,
                    article.pub_year,
                    vector,
                ),
            )
            stored += 1
            print(f"[{stored}/{len(articles)}] Indexed {article.source_id}: {article.title[:60]}")
    return stored


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest open medical abstracts into pgvector.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional Kaggle CSV or JSON file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=25,
        help="Maximum number of articles to ingest.",
    )
    args = parser.parse_args()

    articles = (
        load_local_file(args.input, args.limit)
        if args.input
        else fetch_pubmed_articles(args.limit)
    )
    count = store_articles(articles)
    print(f"Done. Stored {count} ranked vector articles in PostgreSQL.")


if __name__ == "__main__":
    main()
