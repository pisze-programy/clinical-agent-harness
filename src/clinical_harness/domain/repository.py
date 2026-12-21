from __future__ import annotations

from typing import Any

import psycopg

from clinical_harness.domain.models import Patient, Prescription


def fetch_patient_by_id(
    conn: psycopg.Connection[dict[str, Any]],
    patient_id: str,
) -> Patient | None:
    row = conn.execute(
        "SELECT id, full_name, dob, allergies, conditions FROM patients WHERE id = %s",
        (patient_id,),
    ).fetchone()
    if row is None:
        return None
    return Patient.model_validate(row)


def search_patients_by_name(
    conn: psycopg.Connection[dict[str, Any]],
    name_query: str,
) -> list[Patient]:
    rows = conn.execute(
        """
        SELECT id, full_name, dob, allergies, conditions
        FROM patients
        WHERE full_name ILIKE %s
        ORDER BY full_name
        LIMIT 5
        """,
        (f"%{name_query}%",),
    ).fetchall()
    return [Patient.model_validate(row) for row in rows]


def fetch_prescriptions(
    conn: psycopg.Connection[dict[str, Any]],
    patient_id: str,
    active_only: bool = True,
) -> list[Prescription]:
    query = """
        SELECT id, patient_id, drug_name, dosage, frequency, status
        FROM prescriptions
        WHERE patient_id = %s
    """
    params: list[Any] = [patient_id]
    if active_only:
        query += " AND status = 'active'"
    query += " ORDER BY id"
    rows = conn.execute(query, params).fetchall()
    return [Prescription.model_validate(row) for row in rows]
