import re

from pydantic import TypeAdapter

from llm_pipeline.prompts import build_extraction_messages
from llm_pipeline.schemas import MeaningExtraction


def test_extraction_keeps_source_text_separate_from_instructions() -> None:
    source = "  Первый абзац обращения.\nЧто значит {ошибка}?\n\n"

    system, user = build_extraction_messages(source)

    assert system["role"] == "system"
    assert user["role"] == "user"
    assert user["content"] == source
    assert isinstance(system["content"], str)
    assert source not in system["content"]


def test_extraction_instructions_describe_only_the_schema() -> None:
    system, _ = build_extraction_messages("Не приходит письмо со сбросом пароля.")
    assert system["role"] == "system"
    instructions = system["content"]
    assert isinstance(instructions, str)
    assert "JSON" in instructions
    for field in ("category", "intent", "final_answer"):
        assert field not in instructions

    example = re.search(r"\{[^{}]*\}", instructions)
    assert example is not None
    payload = TypeAdapter(dict[str, object]).validate_json(example.group())
    assert payload.keys() == {"meaning", "important_details"}
    MeaningExtraction.model_validate(payload)
