import json
import sys
from typing import NoReturn, TypeVar

from pydantic import BaseModel, ValidationError

from .llm_client import get_response
from .prompts import (
    build_answer_messages,
    build_classification_messages_with_extraction,
    build_extraction_messages,
    build_self_check_messages,
    build_structuring_messages,
)
from .schemas import (
    ClassificationResult,
    FinalAnswer,
    MeaningExtraction,
    SelfCheckResult,
    StructuredFields,
)

_Result = TypeVar("_Result", bound=BaseModel)


def _reject_json_constant(value: str) -> NoReturn:
    # json.loads по умолчанию допускает NaN и Infinity.
    raise ValueError(f"Недопустимая константа JSON: {value}")


def _parse_response(response: str, schema: type[_Result], stage: str) -> _Result | None:
    try:
        data = json.loads(response, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError):
        print(f"{stage}: не удалось разобрать ответ модели как JSON.", file=sys.stderr)
        return None

    try:
        return schema.model_validate(data)
    except ValidationError as error:
        location = error.errors(include_input=False)[0]["loc"]
        message = f"{stage}: ответ модели нарушает контракт."
        if location:
            message += f" Проверьте поле «{location[0]}»."
        print(message, file=sys.stderr)
        return None


def main() -> int:
    text = sys.stdin.read()
    extraction = _parse_response(
        get_response(build_extraction_messages(text)),
        MeaningExtraction,
        "Извлечение смысла",
    )
    if extraction is None:
        return 1
    print("Извлечение смысла: ответ прошёл проверку.", file=sys.stderr)

    classification = _parse_response(
        get_response(build_classification_messages_with_extraction(text, extraction)),
        ClassificationResult,
        "Классификация",
    )
    if classification is None:
        return 1
    print(
        "Классификация: ответ прошёл проверку. "
        f"Категория: {classification.category}.",
        file=sys.stderr,
    )

    fields = _parse_response(
        get_response(build_structuring_messages(text, extraction, classification)),
        StructuredFields,
        "Структурирование",
    )
    if fields is None:
        return 1
    print("Структурирование: ответ прошёл проверку.", file=sys.stderr)

    answer = _parse_response(
        get_response(build_answer_messages(text, extraction, classification, fields)),
        FinalAnswer,
        "Ответ",
    )
    if answer is None:
        return 1
    print("Ответ: ответ прошёл проверку.", file=sys.stderr)

    verdict = _parse_response(
        get_response(
            build_self_check_messages(
                text, extraction, classification, fields, answer
            )
        ),
        SelfCheckResult,
        "Самопроверка",
    )
    if verdict is None:
        return 1
    print(f"Самопроверка: passed={str(verdict.passed).lower()}.", file=sys.stderr)
    if not verdict.passed:
        for issue in verdict.issues:
            print(f"Причина отказа: {issue}", file=sys.stderr)
        return 1

    print(f"Краткое содержание: {fields.summary}")
    print(f"Категория: {classification.category}")
    print(f"Намерение: {classification.intent}")
    print(f"Тональность: {fields.sentiment}")
    print("\nКлючевые мысли:")
    for number, point in enumerate(fields.key_points, start=1):
        print(f"{number}. {point}")
    print(f"\nИтоговый ответ:\n{answer.final_answer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
