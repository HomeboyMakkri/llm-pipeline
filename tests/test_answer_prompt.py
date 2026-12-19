import re

import pytest
from pydantic import TypeAdapter, ValidationError

from llm_pipeline.prompts import ROUTE_INSTRUCTIONS, build_answer_messages
from llm_pipeline.schemas import (
    Category,
    ClassificationResult,
    FinalAnswer,
    MeaningExtraction,
    StructuredFields,
)


def _extraction() -> MeaningExtraction:
    return MeaningExtraction(
        meaning="Автор не может войти в аккаунт.",
        important_details=["Ошибка 403 повторяется."],
    )


def _fields() -> StructuredFields:
    return StructuredFields(
        summary="Автор не может войти в аккаунт после смены пароля.",
        sentiment="Раздражение",
        key_points=["Вход не работает.", "Ошибка 403.", "Автор ждёт решения."],
    )


def test_answer_receives_all_verified_inputs() -> None:
    source = "  Не могу войти в аккаунт.\nОшибка {403} повторяется.\n\n"
    extraction = _extraction()
    fields = _fields()
    classification = ClassificationResult(
        category="support", intent="Получить доступ к аккаунту"
    )

    system, user = build_answer_messages(source, extraction, classification, fields)

    assert system["role"] == "system"
    assert user["role"] == "user"
    content = user["content"]
    assert isinstance(content, str)
    _, separator, tail = content.partition("Исходный текст:")
    assert separator
    assert tail == f"\n{source}"
    for value in (
        extraction.meaning,
        extraction.important_details[0],
        classification.intent,
        fields.summary,
        fields.sentiment,
        *fields.key_points,
    ):
        assert value in content
    assert source not in str(system["content"])
    assert "Категория:" not in content


def test_each_category_adds_exactly_one_route_instruction() -> None:
    source = "Не получается оформить заказ."
    extraction = _extraction()
    fields = _fields()
    common_prompts: set[str] = set()
    user_messages: set[str] = set()

    for category in ROUTE_INSTRUCTIONS:
        classification = ClassificationResult(category=category, intent="Оформить заказ")
        system, user = build_answer_messages(source, extraction, classification, fields)
        content = system.get("content")
        assert isinstance(content, str)
        common, separator, route = content.rpartition("\n\n")
        assert separator
        assert route == f"Инструкция для final_answer: {ROUTE_INSTRUCTIONS[category]}"
        assert category not in content
        for other_category, other_instruction in ROUTE_INSTRUCTIONS.items():
            if other_category != category:
                assert other_instruction not in content
        common_prompts.add(common)
        user_content = user.get("content")
        assert isinstance(user_content, str)
        user_messages.add(user_content)

    assert len(common_prompts) == 1
    assert len(user_messages) == 1


def test_answer_prompt_requests_only_a_nonempty_final_answer() -> None:
    classification = ClassificationResult(category="general_question", intent="Уточнить")
    system, _ = build_answer_messages("Есть вопрос?", _extraction(), classification, _fields())

    instructions = system.get("content")
    assert isinstance(instructions, str)
    assert "Не классифицируй" in instructions
    assert "не пересобирай" in instructions
    assert "общие знания" in instructions
    assert "отсутствие вопроса" in instructions
    example = re.search(r"\{[^{}]*\}", instructions)
    assert example is not None
    payload = TypeAdapter(dict[str, object]).validate_json(example.group())
    assert payload.keys() == {"final_answer"}
    FinalAnswer.model_validate(payload)

    for empty in ("", " \t\n"):
        with pytest.raises(ValidationError):
            FinalAnswer.model_validate({"final_answer": empty})
    for invalid in (42, None):
        with pytest.raises(ValidationError):
            FinalAnswer.model_validate({"final_answer": invalid})


def test_route_table_covers_every_category() -> None:
    assert set(ROUTE_INSTRUCTIONS) == set(Category.__args__)
