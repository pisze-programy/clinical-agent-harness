from __future__ import annotations

from pydantic import BaseModel, Field


class Patient(BaseModel):
    id: str
    full_name: str
    dob: str
    allergies: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)


class Prescription(BaseModel):
    id: str
    patient_id: str
    drug_name: str
    dosage: str
    frequency: str
    status: str


class RankedArticle(BaseModel):
    source_id: str
    title: str
    abstract: str
    journal: str
    pub_year: int
    score: float


class Citation(BaseModel):
    source_type: str
    source_id: str
    label: str
