import re
from typing import get_args

from pydantic import TypeAdapter

from llm_pipeline.prompts import build_classification_messages_with_extraction
from llm_pipeline.schemas import Category, ClassificationResult, MeaningExtraction


def test_extraction_changes_only_its_input_to_classifier() -> None:
    source = "  Не приходит письмо для сброса пароля.\nПроверьте адрес {почты}.\n\n"
    first = MeaningExtraction(
        meaning="Не приходит письмо для сброса пароля.",
        important_details=["Адрес почты указан верно."],
    )
    second = MeaningExtraction(
        meaning="Автор ждёт письмо, но не получает его.",
        important_details=["В адресе почты может быть опечатка."],
    )

    first_system, first_user = build_classification_messages_with_extraction(
        source, first
    )
    second_system, second_user = build_classification_messages_with_extraction(
        source, second
    )

    assert first_system == second_system
    assert first_user["role"] == "user"
    assert second_user["role"] == "user"
    first_content = first_user["content"]
    second_content = second_user["content"]
    assert isinstance(first_content, str)
    assert isinstance(second_content, str)

    first_extraction, first_separator, first_tail = first_content.partition(
        "Исходный текст:"
    )
    second_extraction, second_separator, second_tail = second_content.partition(
        "Исходный текст:"
    )
    assert first_separator
    assert second_separator
    assert first_tail == second_tail == f"\n{source}"
    assert first_extraction != second_extraction
    assert first.meaning in first_extraction
    assert second.meaning in second_extraction
    for detail in first.important_details:
        assert detail in first_extraction
    for detail in second.important_details:
        assert detail in second_extraction


def test_classifier_rules_and_format_stay_the_same() -> None:
    extraction = MeaningExtraction(
        meaning="Автор просит вернуть деньги.", important_details=[]
    )
    system, user = build_classification_messages_with_extraction(
        "Верните деньги за заказ.", extraction
    )
    assert system["role"] == "system"
    assert user["role"] == "user"
    instructions = system["content"]
    assert isinstance(instructions, str)
    assert set(get_args(Category)) <= set(re.findall(r"\b\w+\b", instructions))
    assert "главной цели" in instructions
    assert "опирайся на исходный текст" in instructions
    assert "Нет выделенных деталей." in str(user["content"])

    example = re.search(r"\{[^{}]*\}", instructions)
    assert example is not None
    payload = TypeAdapter(dict[str, object]).validate_json(example.group())
    assert payload.keys() == {"category", "intent"}
    ClassificationResult.model_validate(payload)
