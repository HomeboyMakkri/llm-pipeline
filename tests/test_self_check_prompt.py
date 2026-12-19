import re

import pytest
from pydantic import TypeAdapter, ValidationError

from llm_pipeline.prompts import build_self_check_messages
from llm_pipeline.schemas import (
    ClassificationResult,
    FinalAnswer,
    MeaningExtraction,
    SelfCheckResult,
    StructuredFields,
)


def test_self_check_receives_all_verified_inputs_and_source() -> None:
    source = "  Не могу войти в аккаунт.\nОшибка {403} повторяется.\n\n"
    extraction = MeaningExtraction(
        meaning="Автор не может войти в аккаунт.",
        important_details=["Ошибка 403 повторяется."],
    )
    classification = ClassificationResult(
        category="support", intent="Получить доступ к аккаунту"
    )
    fields = StructuredFields(
        summary="Автор не может войти в аккаунт.",
        sentiment="Нейтральная",
        key_points=["Ошибка 403.", "Проблема повторяется.", "Нужна помощь."],
    )
    answer = FinalAnswer(final_answer="Попробуйте сбросить пароль.")

    system, user = build_self_check_messages(
        source, extraction, classification, fields, answer
    )

    assert system["role"] == "system"
    assert user["role"] == "user"
    content = user["content"]
    assert isinstance(content, str)
    _, separator, tail = content.partition("Исходный текст:")
    assert separator
    assert tail == f"\n{source}"
    for value in (
        extraction.meaning,
        *extraction.important_details,
        classification.category,
        classification.intent,
        fields.summary,
        fields.sentiment,
        *fields.key_points,
        answer.final_answer,
    ):
        assert value in content
    assert source not in str(system["content"])


def test_self_check_prompt_uses_source_and_does_not_rewrite() -> None:
    extraction = MeaningExtraction(meaning="Есть проблема.", important_details=[])
    classification = ClassificationResult(category="support", intent="Получить помощь")
    fields = StructuredFields(
        summary="Проблема.",
        sentiment="Нейтральная",
        key_points=["Первая.", "Вторая.", "Третья."],
    )
    answer = FinalAnswer(final_answer="Проверьте настройки.")

    system, _ = build_self_check_messages(
        "Не работает вход.", extraction, classification, fields, answer
    )

    instructions = system.get("content")
    assert isinstance(instructions, str)
    assert "исходный текст" in instructions
    assert "Не переписывай" in instructions
    assert "противореч" in instructions
    assert "пропущена" in instructions

    examples = re.findall(r"\{[^{}]*\}", instructions)
    assert len(examples) == 2
    for example in examples:
        payload = TypeAdapter(dict[str, object]).validate_json(example)
        assert payload.keys() == {"passed", "issues"}
        SelfCheckResult.model_validate(payload)


def test_self_check_result_accepts_only_consistent_strict_verdicts() -> None:
    assert SelfCheckResult.model_validate({"passed": True, "issues": []}).passed
    failed = SelfCheckResult.model_validate(
        {"passed": False, "issues": ["Ответ противоречит тексту"]}
    )
    assert failed.issues == ["Ответ противоречит тексту"]

    invalid_payloads: tuple[dict[str, object], ...] = (
        {"passed": True, "issues": ["Есть проблема"]},
        {"passed": False, "issues": []},
        {"passed": "true", "issues": []},
        {"passed": False, "issues": [""]},
        {"passed": False, "issues": ["  "]},
        {"passed": False, "issues": [42]},
        {"passed": False, "issues": [], "extra": "неизвестное поле"},
    )
    for payload in invalid_payloads:
        with pytest.raises(ValidationError):
            SelfCheckResult.model_validate(payload)
