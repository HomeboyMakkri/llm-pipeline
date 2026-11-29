"""Схемы структурированных ответов модели."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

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
