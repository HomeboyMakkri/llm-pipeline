"""Схемы структурированных ответов модели."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_NonEmptyStr = Annotated[str, Field(pattern=r"\S")]


class GenerationResult(BaseModel):
    model_config = ConfigDict(strict=True)

    summary: str
    sentiment: str
    key_points: list[str] = Field(min_length=3, max_length=3)
    final_answer: str


Category = Literal["support", "feedback", "complaint", "sales", "general_question"]


class ClassificationResult(BaseModel):
    model_config = ConfigDict(strict=True)

    category: Category
    intent: str = Field(pattern=r"\S")


class MeaningExtraction(BaseModel):
    model_config = ConfigDict(strict=True)

    meaning: _NonEmptyStr
    important_details: list[_NonEmptyStr]


class StructuredFields(BaseModel):
    model_config = ConfigDict(strict=True)

    summary: str
    sentiment: str
    key_points: list[str] = Field(min_length=3, max_length=3)


class FinalAnswer(BaseModel):
    model_config = ConfigDict(strict=True)

    final_answer: _NonEmptyStr


class SelfCheckResult(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    passed: bool
    issues: list[_NonEmptyStr]

    @model_validator(mode="after")
    def validate_verdict(self) -> "SelfCheckResult":
        if self.passed and self.issues:
            raise ValueError("A passed result must not contain issues")
        if not self.passed and not self.issues:
            raise ValueError("A failed result must contain at least one issue")
        return self
