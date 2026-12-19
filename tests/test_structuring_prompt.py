import re

import pytest
from pydantic import TypeAdapter, ValidationError

from llm_pipeline.prompts import build_structuring_messages
from llm_pipeline.schemas import (
    ClassificationResult,
    MeaningExtraction,
    StructuredFields,
)


def test_structuring_receives_text_extraction_and_classification() -> None:
    source = "  Не могу войти в аккаунт.\nОшибка {403} повторяется.\n\n"
    extraction = MeaningExtraction(
        meaning="Автор не может войти в аккаунт.",
        important_details=["Ошибка 403 повторяется."],
    )
    classification = ClassificationResult(
        category="support", intent="Получить доступ к аккаунту"
    )

    system, user = build_structuring_messages(source, extraction, classification)

    assert system["role"] == "system"
    assert user["role"] == "user"
    content = user["content"]
    assert isinstance(content, str)
    _, separator, tail = content.partition("Исходный текст:")
    assert separator
    assert tail == f"\n{source}"
    for value in (
        "Автор не может войти в аккаунт.",
        "Ошибка 403 повторяется.",
        "support",
        "Получить доступ к аккаунту",
    ):
        assert value in content
    assert source not in str(system["content"])


def test_structuring_prompt_requests_only_three_fields() -> None:
    extraction = MeaningExtraction(meaning="Короткий текст.", important_details=[])
    classification = ClassificationResult(category="support", intent="Получить помощь")

    system, _ = build_structuring_messages("Помогите.", extraction, classification)

    instructions = system.get("content")
    assert isinstance(instructions, str)
    assert "JSON" in instructions
    assert "60 слов" in instructions
    assert "ровно три" in instructions
    assert "final_answer" not in instructions
    assert "Не классифицируй" in instructions

    example = re.search(r"\{[^{}]*\}", instructions)
    assert example is not None
    payload = TypeAdapter(dict[str, object]).validate_json(example.group())
    assert payload.keys() == {"summary", "sentiment", "key_points"}
    StructuredFields.model_validate(payload)


def test_structured_fields_require_exactly_three_key_points() -> None:
    valid = {
        "summary": "Краткое содержание.",
        "sentiment": "Нейтральная",
        "key_points": ["Первая мысль.", "Вторая мысль.", "Третья мысль."],
    }
    result = StructuredFields.model_validate(valid)
    assert result.key_points == valid["key_points"]

    for count in (2, 4):
        payload = {**valid, "key_points": [f"Мысль {number}" for number in range(count)]}
        with pytest.raises(ValidationError):
            StructuredFields.model_validate(payload)
    for payload in (
        {"sentiment": "Нейтральная", "key_points": valid["key_points"]},
        {**valid, "key_points": ["Первая мысль.", "Вторая мысль.", 42]},
    ):
        with pytest.raises(ValidationError):
            StructuredFields.model_validate(payload)
