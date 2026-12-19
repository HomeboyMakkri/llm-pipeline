from openai.types.chat import ChatCompletionMessageParam

from .schemas import (
    Category,
    ClassificationResult,
    FinalAnswer,
    MeaningExtraction,
    StructuredFields,
)

SYSTEM_PROMPT = (
    "Опирайся на исходный текст. Не выдумывай факты и не добавляй сведений, "
    "которых нет в исходном тексте."
)

EXTRACTION_SYSTEM_PROMPT = SYSTEM_PROMPT + (
    "\n\nИзвлеки основной смысл исходного текста и важные детали.\n"
    "Не классифицируй запрос, не определяй намерение автора и не составляй "
    "ответ.\n"
    "Верни ровно один JSON-объект с двумя полями meaning и important_details, "
    "без Markdown-обёртки и пояснений до или после объекта. "
    "meaning — непустая строка с основным смыслом. "
    "important_details — массив непустых строк с деталями, важными для понимания "
    "текста; если таких деталей нет, верни пустой массив и не придумывай их. "
    "Пример:\n"
    '{"meaning": "Основной смысл текста", '
    '"important_details": ["Важная деталь из текста"]}'
)

CLASSIFICATION_SYSTEM_PROMPT = SYSTEM_PROMPT + (
    "\n\nОпредели категорию запроса и кратко опиши, чего хочет автор.\n"
    "- support: помощь с проблемой или настройкой.\n"
    "- feedback: отзыв или предложение без требования исправить конкретную ситуацию.\n"
    "- complaint: претензия с ожиданием исправления или компенсации.\n"
    "- sales: интерес к покупке, ценам или условиям.\n"
    "- general_question: остальные вопросы и тексты без явного запроса.\n"
    "Если в тексте несколько целей, выбирай категорию по главной цели автора, "
    "а не по тональности. Если запроса нет, укажи это в intent, не приписывая "
    "автору цель.\n\n"
    "Верни ровно один JSON-объект с двумя строковыми полями category и intent, "
    "без Markdown-обёртки и пояснений до или после объекта. Пример:\n"
    '{"category": "support", "intent": "Узнать, как сбросить пароль"}'
)

CLASSIFICATION_WITH_EXTRACTION_SYSTEM_PROMPT = CLASSIFICATION_SYSTEM_PROMPT + (
    "\n\nДополнительно используй переданное извлечение смысла. "
    "Если извлечение расходится с исходным текстом, опирайся на исходный текст."
)

ROUTE_INSTRUCTIONS: dict[Category, str] = {
    "support": "Дай структурированные шаги для решения проблемы или настройки.",
    "feedback": "Поблагодари за отзыв и отрази его суть.",
    "complaint": (
        "Признай неудобство и предложи следующий шаг без необоснованных обещаний."
    ),
    "sales": "Кратко опиши пользу и следующий шаг, не выдумывай цены и условия.",
    "general_question": "Ответь прямо, а если явного вопроса нет, попроси уточнение.",
}

GENERATION_SYSTEM_PROMPT = SYSTEM_PROMPT + (
    "\n\nИспользуй переданное намерение. Не классифицируй текст повторно "
    "и не определяй намерение заново.\n"
    "Верни ровно один JSON-объект без Markdown-обёртки и пояснений вокруг него. "
    "Используй только четыре поля из примера. В summary используй не более 60 слов, "
    "в key_points помести ровно три ключевые мысли, а в final_answer дай краткий "
    "ответ по инструкции ниже.\n"
    "{\n"
    '  "summary": "Краткое содержание",\n'
    '  "sentiment": "Метка тональности текста",\n'
    '  "key_points": ["Первая ключевая мысль", "Вторая ключевая мысль", '
    '"Третья ключевая мысль"],\n'
    '  "final_answer": "Короткий полезный ответ"\n'
    "}"
)


STRUCTURING_SYSTEM_PROMPT = SYSTEM_PROMPT + (
    "\n\nСоставь структурированные поля по исходному тексту, извлечённому смыслу "
    "и проверенной классификации. Не классифицируй текст повторно и не составляй "
    "ответ автору.\n"
    "Верни ровно один JSON-объект с тремя полями summary, sentiment и key_points, "
    "без Markdown-обёртки и пояснений до или после объекта. "
    "В summary используй не более 60 слов. В key_points помести ровно три "
    "ключевые мысли. Пример:\n"
    '{"summary": "Краткое содержание", "sentiment": "Метка тональности", '
    '"key_points": ["Первая мысль", "Вторая мысль", "Третья мысль"]}'
)

ANSWER_SYSTEM_PROMPT = SYSTEM_PROMPT + (
    "\n\nСоставь итоговый ответ, используя исходный текст, извлечённый смысл, "
    "проверенное намерение и структурированные поля. Не классифицируй текст "
    "повторно и не пересобирай summary, sentiment или key_points.\n"
    "Не выдавай общие пояснения за факты о конкретном случае. Для общего вопроса "
    "можно опираться на общие знания, если они не противоречат исходному тексту; "
    "отсутствие ответа в тексте не означает отсутствие вопроса.\n"
    "Верни ровно один JSON-объект с единственным непустым строковым полем "
    "final_answer, без Markdown-обёртки и пояснений до или после объекта. Пример:\n"
    '{"final_answer": "Короткий полезный ответ"}'
)

SELF_CHECK_SYSTEM_PROMPT = SYSTEM_PROMPT + (
    "\n\nПроверь структурированные поля и итоговый ответ по исходному тексту. "
    "Найди противоречия и пропуски деталей, важных для намерения автора. "
    "Извлечение смысла и классификация помогают проверке, но исходный текст "
    "остаётся главным источником.\n"
    "Для каждого замечания укажи, что именно противоречит исходному тексту "
    "или какая важная деталь пропущена. Не переписывай и не исправляй ответ. "
    "Если существенных проблем нет, верни passed=true и пустой issues; "
    "если есть хотя бы одна проблема, верни passed=false и перечисли её в issues.\n"
    "Верни ровно один JSON-объект с полями passed и issues, без Markdown "
    "и пояснений до или после объекта. Примеры:\n"
    '{"passed": true, "issues": []}\n'
    '{"passed": false, "issues": ["Ответ противоречит исходному тексту"]}'
)


def _format_extraction(extraction: MeaningExtraction) -> str:
    """Отформатировать проверенное извлечение для сообщения user."""
    if extraction.important_details:
        details = "\n".join(f"- {detail}" for detail in extraction.important_details)
    else:
        details = "Нет выделенных деталей."
    return (
        f"Извлечённый смысл:\n{extraction.meaning}\n\n"
        f"Важные детали:\n{details}"
    )


def build_extraction_messages(text: str) -> list[ChatCompletionMessageParam]:
    """Сформировать сообщения для извлечения смысла без изменения текста."""
    return [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]


def build_classification_messages(text: str) -> list[ChatCompletionMessageParam]:
    """Сформировать сообщения для классификации, не изменяя исходный текст."""
    return [
        {"role": "system", "content": CLASSIFICATION_SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]


def build_classification_messages_with_extraction(
    text: str, extraction: MeaningExtraction
) -> list[ChatCompletionMessageParam]:
    """Сформировать сообщения классификации с проверенным извлечением."""
    return [
        {"role": "system", "content": CLASSIFICATION_WITH_EXTRACTION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"{_format_extraction(extraction)}\n\n"
                f"Исходный текст:\n{text}"
            ),
        },
    ]


def build_structuring_messages(
    text: str, extraction: MeaningExtraction, classification: ClassificationResult
) -> list[ChatCompletionMessageParam]:
    """Сформировать сообщения для структурирования без итогового ответа."""
    return [
        {"role": "system", "content": STRUCTURING_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"{_format_extraction(extraction)}\n\n"
                f"Категория: {classification.category}\n"
                f"Намерение автора:\n{classification.intent}\n\n"
                f"Исходный текст:\n{text}"
            ),
        },
    ]


def build_answer_messages(
    text: str,
    extraction: MeaningExtraction,
    classification: ClassificationResult,
    fields: StructuredFields,
) -> list[ChatCompletionMessageParam]:
    """Сформировать сообщения ответа с одной инструкцией по категории."""
    instruction = ROUTE_INSTRUCTIONS[classification.category]
    points = "\n".join(
        f"{number}. {point}"
        for number, point in enumerate(fields.key_points, start=1)
    )
    return [
        {
            "role": "system",
            "content": f"{ANSWER_SYSTEM_PROMPT}\n\nИнструкция для final_answer: {instruction}",
        },
        {
            "role": "user",
            "content": (
                f"{_format_extraction(extraction)}\n\n"
                f"Намерение автора:\n{classification.intent}\n\n"
                f"Краткое содержание:\n{fields.summary}\n\n"
                f"Тональность:\n{fields.sentiment}\n\n"
                f"Ключевые мысли:\n{points}\n\n"
                f"Исходный текст:\n{text}"
            ),
        },
    ]


def build_generation_messages(
    text: str, classification: ClassificationResult
) -> list[ChatCompletionMessageParam]:
    """Сформировать сообщения с инструкцией для уже проверенной категории."""
    instruction = ROUTE_INSTRUCTIONS[classification.category]
    return [
        {
            "role": "system",
            "content": f"{GENERATION_SYSTEM_PROMPT}\n\nИнструкция для final_answer: {instruction}",
        },
        {
            "role": "user",
            "content": f"Намерение автора:\n{classification.intent}\n\nИсходный текст:\n{text}",
        },
    ]


def build_self_check_messages(
    text: str,
    extraction: MeaningExtraction,
    classification: ClassificationResult,
    fields: StructuredFields,
    answer: FinalAnswer,
) -> list[ChatCompletionMessageParam]:
    """Сформировать сообщения для проверки готового ответа по источнику."""
    points = "\n".join(
        f"{number}. {point}"
        for number, point in enumerate(fields.key_points, start=1)
    )
    return [
        {"role": "system", "content": SELF_CHECK_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"{_format_extraction(extraction)}\n\n"
                f"Категория: {classification.category}\n"
                f"Намерение автора:\n{classification.intent}\n\n"
                f"Краткое содержание:\n{fields.summary}\n\n"
                f"Тональность:\n{fields.sentiment}\n\n"
                f"Ключевые мысли:\n{points}\n\n"
                f"Итоговый ответ:\n{answer.final_answer}\n\n"
                f"Исходный текст:\n{text}"
            ),
        },
    ]
