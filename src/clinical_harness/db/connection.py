from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from clinical_harness.config import Settings, get_settings


@contextmanager
def get_connection(
    settings: Settings | None = None,
    *,
    register_vec: bool = True,
) -> Iterator[psycopg.Connection[dict[str, Any]]]:
    cfg = settings or get_settings()
    conn = psycopg.connect(cfg.database_url, row_factory=dict_row)
    try:
        if register_vec:
            register_vector(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
