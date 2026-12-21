from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from clinical_harness.db.connection import get_connection

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "src" / "clinical_harness" / "db" / "schema.sql"
SEED_PATH = ROOT / "data" / "seed_patients.json"


def init_database() -> None:
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    patients: list[dict[str, Any]] = json.loads(SEED_PATH.read_text(encoding="utf-8"))

    with get_connection(register_vec=False) as conn:
        conn.execute(schema_sql)

    with get_connection() as conn:
        for item in patients:
            conn.execute(
                """
                INSERT INTO patients (id, full_name, dob, allergies, conditions)
                VALUES (%s, %s, %s, %s::jsonb, %s::jsonb)
                ON CONFLICT (id) DO UPDATE SET
                    full_name = EXCLUDED.full_name,
                    dob = EXCLUDED.dob,
                    allergies = EXCLUDED.allergies,
                    conditions = EXCLUDED.conditions
                """,
                (
                    item["id"],
                    item["full_name"],
                    item["dob"],
                    json.dumps(item["allergies"]),
                    json.dumps(item["conditions"]),
                ),
            )
            for rx in item["prescriptions"]:
                conn.execute(
                    """
                    INSERT INTO prescriptions (id, patient_id, drug_name, dosage, frequency, status)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        drug_name = EXCLUDED.drug_name,
                        dosage = EXCLUDED.dosage,
                        frequency = EXCLUDED.frequency,
                        status = EXCLUDED.status
                    """,
                    (
                        rx["id"],
                        item["id"],
                        rx["drug_name"],
                        rx["dosage"],
                        rx["frequency"],
                        rx["status"],
                    ),
                )

    print(f"Database ready. Seeded {len(patients)} patients.")


if __name__ == "__main__":
    init_database()
