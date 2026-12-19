import json
import logging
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
logger = logging.getLogger("llm_pipeline")


def _configure_logging() -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def _reject_json_constant(value: str) -> NoReturn:
    # json.loads по умолчанию допускает NaN и Infinity.
    raise ValueError(f"Недопустимая константа JSON: {value}")


def _parse_response(response: str, schema: type[_Result], stage: str) -> _Result | None:
    try:
        data = json.loads(response, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError):
        logger.error("%s: не удалось разобрать ответ модели как JSON.", stage)
        return None

    try:
        return schema.model_validate(data)
    except ValidationError as error:
        location = error.errors(include_input=False)[0]["loc"]
        message = f"{stage}: ответ модели нарушает контракт."
        if location:
            message += f" Проверьте поле «{location[0]}»."
        logger.error(message)
        return None


def main() -> int:
    _configure_logging()
    text = sys.stdin.read()

    logger.info("Извлечение смысла: запрос к модели.")
    extraction = _parse_response(
        get_response(build_extraction_messages(text)),
        MeaningExtraction,
        "Извлечение смысла",
    )
    if extraction is None:
        return 1
    logger.info("Извлечение смысла: ответ прошёл проверку.")

    logger.info("Классификация: запрос к модели.")
    classification = _parse_response(
        get_response(build_classification_messages_with_extraction(text, extraction)),
        ClassificationResult,
        "Классификация",
    )
    if classification is None:
        return 1
    logger.info(
        "Классификация: ответ прошёл проверку. Категория: %s.",
        classification.category,
    )

    logger.info("Структурирование: запрос к модели.")
    fields = _parse_response(
        get_response(build_structuring_messages(text, extraction, classification)),
        StructuredFields,
        "Структурирование",
    )
    if fields is None:
        return 1
    logger.info("Структурирование: ответ прошёл проверку.")

    logger.info("Ответ: запрос к модели.")
    answer = _parse_response(
        get_response(build_answer_messages(text, extraction, classification, fields)),
        FinalAnswer,
        "Ответ",
    )
    if answer is None:
        return 1
    logger.info("Ответ: ответ прошёл проверку.")

    logger.info("Самопроверка: запрос к модели.")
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
    logger.info("Самопроверка: passed=%s.", str(verdict.passed).lower())
    if not verdict.passed:
        for issue in verdict.issues:
            logger.error("Причина отказа: %s", issue)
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
