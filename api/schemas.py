"""Schémas Pydantic : validation stricte des entrées / sorties de l'API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EXAMPLE_EMPLOYEE = {
    "Age": 29, "BusinessTravel": "Travel_Frequently", "DailyRate": 350, "Department": "Sales",
    "DistanceFromHome": 22, "Education": 2, "EducationField": "Marketing", "EnvironmentSatisfaction": 1,
    "Gender": "Male", "HourlyRate": 45, "JobInvolvement": 2, "JobLevel": 1, "JobRole": "Sales Representative",
    "JobSatisfaction": 1, "MaritalStatus": "Single", "MonthlyIncome": 2100, "MonthlyRate": 9000,
    "NumCompaniesWorked": 5, "OverTime": "Yes", "PercentSalaryHike": 11, "PerformanceRating": 3,
    "RelationshipSatisfaction": 2, "StockOptionLevel": 0, "TotalWorkingYears": 4, "TrainingTimesLastYear": 2,
    "WorkLifeBalance": 1, "YearsAtCompany": 1, "YearsInCurrentRole": 0, "YearsSinceLastPromotion": 0,
    "YearsWithCurrManager": 0,
}


class Employee(BaseModel):
    """Caractéristiques d'un employé (30 variables du dataset IBM HR Analytics)."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE_EMPLOYEE})

    Age: int = Field(..., ge=18, le=70)
    BusinessTravel: Literal["Non-Travel", "Travel_Frequently", "Travel_Rarely"]
    DailyRate: int = Field(..., ge=0)
    Department: Literal["Human Resources", "Research & Development", "Sales"]
    DistanceFromHome: int = Field(..., ge=0, le=100)
    Education: int = Field(..., ge=1, le=5, description="1 Below College … 5 Doctor")
    EducationField: Literal["Human Resources", "Life Sciences", "Marketing", "Medical", "Other", "Technical Degree"]
    EnvironmentSatisfaction: int = Field(..., ge=1, le=4)
    Gender: Literal["Female", "Male"]
    HourlyRate: int = Field(..., ge=0)
    JobInvolvement: int = Field(..., ge=1, le=4)
    JobLevel: int = Field(..., ge=1, le=5)
    JobRole: Literal[
        "Healthcare Representative", "Human Resources", "Laboratory Technician", "Manager",
        "Manufacturing Director", "Research Director", "Research Scientist",
        "Sales Executive", "Sales Representative",
    ]
    JobSatisfaction: int = Field(..., ge=1, le=4)
    MaritalStatus: Literal["Divorced", "Married", "Single"]
    MonthlyIncome: int = Field(..., ge=0)
    MonthlyRate: int = Field(..., ge=0)
    NumCompaniesWorked: int = Field(..., ge=0, le=20)
    OverTime: Literal["No", "Yes"]
    PercentSalaryHike: int = Field(..., ge=0, le=100)
    PerformanceRating: int = Field(..., ge=1, le=4)
    RelationshipSatisfaction: int = Field(..., ge=1, le=4)
    StockOptionLevel: int = Field(..., ge=0, le=3)
    TotalWorkingYears: int = Field(..., ge=0, le=50)
    TrainingTimesLastYear: int = Field(..., ge=0, le=20)
    WorkLifeBalance: int = Field(..., ge=1, le=4)
    YearsAtCompany: int = Field(..., ge=0, le=50)
    YearsInCurrentRole: int = Field(..., ge=0, le=50)
    YearsSinceLastPromotion: int = Field(..., ge=0, le=50)
    YearsWithCurrManager: int = Field(..., ge=0, le=50)


class BatchRequest(BaseModel):
    employees: list[Employee] = Field(..., min_length=1, max_length=1000)


class Prediction(BaseModel):
    attrition: Literal["Yes", "No"]
    attrition_probability: float = Field(..., ge=0, le=1)
    risk_level: Literal["low", "medium", "high"]


class BatchPrediction(BaseModel):
    predictions: list[Prediction]
    n_at_risk: int


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str
    threshold: float
    trained_at: str
    test_metrics: dict[str, float]
    features: list[str]


class Health(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None
