import io
import json
import runpy
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx
from openai import OpenAI
from pydantic import TypeAdapter
from typing_extensions import TypedDict

from llm_pipeline.schemas import Category


class _StubResponse(TypedDict):
    summary: str
    category: Category
    intent: str
    sentiment: str
    key_points: list[str]
    final_answer: str


class _ExtractionPayload(TypedDict):
    meaning: str
    important_details: list[str]


class _ClassificationPayload(TypedDict):
    category: Category
    intent: str


class _StructuringPayload(TypedDict):
    summary: str
    sentiment: str
    key_points: list[str]


class _AnswerPayload(TypedDict):
    final_answer: str


class _VerdictPayload(TypedDict):
    passed: bool
    issues: list[str]


class _RequestMessage(TypedDict):
    role: str
    content: str


class _RequestBody(TypedDict):
    messages: list[_RequestMessage]


_REQUEST_BODY: TypeAdapter[_RequestBody] = TypeAdapter(_RequestBody)

ROOT = Path(__file__).resolve().parents[1]
RESPONSES: dict[str, _StubResponse] = {
    "kolobok.txt": {
        "summary": "Колобок убегает от деда и бабки, но попадается лисе.",
        "category": "general_question",
        "intent": "Явного запроса нет: автор рассказывает сказку.",
        "sentiment": "Шутливая с печальным финалом",
        "key_points": [
            "Бабка печёт колобок из остатков муки.",
            "Колобок поёт зверям песенку и убегает.",
            "Лиса просит спеть поближе и съедает его.",
        ],
        "final_answer": "Хитрость лисы срабатывает там, где прямые угрозы не помогли.",
    },
    "3pigs.txt": {
        "summary": "Три брата строят разные дома, но от волка их спасает каменный дом.",
        "category": "general_question",
        "intent": "Явного запроса нет: автор рассказывает о трёх поросятах.",
        "sentiment": "Тревожная с радостным финалом",
        "key_points": [
            "Наф-Наф заранее готовится к холодам.",
            "Волк разрушает дома двух братьев.",
            "Все трое укрываются у Наф-Нафа и остаются жить вместе.",
        ],
        "final_answer": "Сказка показывает, зачем готовиться заранее и помогать друг другу.",
    },
    "pismo_tatiane.txt": {
        "summary": "Татьяна признаётся адресату в любви и ждёт его ответа.",
        "category": "general_question",
        "intent": "Явного запроса к читателю нет: автор передаёт признание Татьяны.",
        "sentiment": "Тревожная и взволнованная",
        "key_points": [
            "Сначала Татьяна хотела скрыть свои чувства.",
            "Она видит во встрече с адресатом знак судьбы.",
            "Татьяна боится укора, но доверяет его чести.",
        ],
        "final_answer": "В письме надежда на взаимность соседствует со страхом быть отвергнутой.",
    },
    "support_request.txt": {
        "summary": "Пользовательница не может скачать октябрьский счёт и просит выслать его на почту.",
        "category": "support",
        "intent": "Получить октябрьский счёт по почте.",
        "sentiment": "Нейтральная",
        "key_points": [
            "Счёт не открывается в личном кабинете.",
            "Повторная попытка скачивания не помогла.",
            "Пользовательница хочет получить счёт по почте.",
        ],
        "final_answer": "Проверьте ошибку {invoice_unavailable} и помогите отправить октябрьский счёт на почту.",
    },
    "product_review.txt": {
        "summary": "Термокружка сохраняет тепло, но её крышка протекает на боку.",
        "category": "feedback",
        "intent": "Рассказать о достоинствах и недостатках кружки.",
        "sentiment": "Смешанная",
        "key_points": [
            "Напиток остаётся тёплым до обеда.",
            "Кружку удобно держать в руке.",
            "В сумке крышка подтекает, если кружка лежит на боку.",
        ],
        "final_answer": "Кружка подходит для стола, а в сумке её лучше держать вертикально.",
    },
}


def _valid_replies(response: _StubResponse) -> list[str]:
    extraction: _ExtractionPayload = {
        "meaning": response["summary"],
        "important_details": [response["key_points"][0]],
    }
    classification: _ClassificationPayload = {
        "category": response["category"],
        "intent": response["intent"],
    }
    structuring: _StructuringPayload = {
        "summary": response["summary"],
        "sentiment": response["sentiment"],
        "key_points": response["key_points"],
    }
    answer: _AnswerPayload = {"final_answer": response["final_answer"]}
    verdict: _VerdictPayload = {"passed": True, "issues": []}
    return [
        json.dumps(payload, ensure_ascii=False)
        for payload in (extraction, classification, structuring, answer, verdict)
    ]


class RoutedCliTest(unittest.TestCase):
    def test_cli_runs_five_stages_for_each_example(self) -> None:
        for filename, response in RESPONSES.items():
            with self.subTest(filename=filename):
                self.check_example(filename, response)

    def check_example(self, filename: str, response: _StubResponse) -> None:
        text = (ROOT / filename).read_text(encoding="utf-8")
        code, stdout, stderr, requests = self.run_cli(
            text, _valid_replies(response)
        )

        self.assertEqual(code, 0)
        self.assertEqual(
            stderr,
            "INFO llm_pipeline: Извлечение смысла: запрос к модели.\n"
            "INFO llm_pipeline: Извлечение смысла: ответ прошёл проверку.\n"
            "INFO llm_pipeline: Классификация: запрос к модели.\n"
            "INFO llm_pipeline: Классификация: ответ прошёл проверку. "
            f"Категория: {response['category']}.\n"
            "INFO llm_pipeline: Структурирование: запрос к модели.\n"
            "INFO llm_pipeline: Структурирование: ответ прошёл проверку.\n"
            "INFO llm_pipeline: Ответ: запрос к модели.\n"
            "INFO llm_pipeline: Ответ: ответ прошёл проверку.\n"
            "INFO llm_pipeline: Самопроверка: запрос к модели.\n"
            "INFO llm_pipeline: Самопроверка: passed=true.\n",
        )
        self.assertNotIn(text, stderr)
        self.assertNotIn("local-test-key", stderr)
        self.assertEqual(len(requests), 5)

        extraction_request, classification_request, structuring_request, answer_request, self_check_request = requests
        self.assertEqual(
            extraction_request["messages"][1], {"role": "user", "content": text}
        )

        detail = response["key_points"][0]
        for request in (
            classification_request,
            structuring_request,
            answer_request,
            self_check_request,
        ):
            content = request["messages"][1]["content"]
            _, separator, tail = content.partition("Исходный текст:")
            self.assertTrue(separator)
            self.assertEqual(tail, f"\n{text}")
            self.assertIn(response["summary"], content)
            self.assertIn(detail, content)

        self.assertIn(
            "опирайся на исходный текст",
            classification_request["messages"][0]["content"],
        )
        self.assertIn(
            response["category"],
            classification_request["messages"][0]["content"],
        )

        structuring_content = structuring_request["messages"][1]["content"]
        self.assertIn(response["category"], structuring_content)
        self.assertIn(response["intent"], structuring_content)
        self.assertNotIn("final_answer", structuring_request["messages"][0]["content"])

        answer_content = answer_request["messages"][1]["content"]
        for value in (
            response["intent"],
            response["summary"],
            response["sentiment"],
            *response["key_points"],
        ):
            self.assertIn(value, answer_content)
        route_cues: dict[str, str] = {
            "general_question": "попроси уточнение",
            "support": "структурированные шаги",
            "feedback": "Поблагодари",
        }
        self.assertIn(
            route_cues[response["category"]],
            answer_request["messages"][0]["content"],
        )

        self_check_content = self_check_request["messages"][1]["content"]
        for value in (
            response["category"],
            response["intent"],
            response["summary"],
            response["sentiment"],
            *response["key_points"],
            response["final_answer"],
        ):
            self.assertIn(value, self_check_content)

        first, second, third = response["key_points"]
        self.assertEqual(
            stdout,
            f"Краткое содержание: {response['summary']}\n"
            f"Категория: {response['category']}\n"
            f"Намерение: {response['intent']}\n"
            f"Тональность: {response['sentiment']}\n\n"
            "Ключевые мысли:\n"
            f"1. {first}\n2. {second}\n3. {third}\n\n"
            f"Итоговый ответ:\n{response['final_answer']}\n",
        )

    def test_invalid_answers_report_the_stage_without_partial_output(self) -> None:
        extraction = '{"meaning":"Смысл.","important_details":[]}'
        classification = '{"category":"support","intent":"Сбросить пароль"}'
        structuring = (
            '{"summary":"Вопрос","sentiment":"Нейтральная",'
            '"key_points":["Первая мысль","Вторая мысль","Третья мысль"]}'
        )
        answer = '{"final_answer":"Откройте настройки."}'
        invalid_structuring = (
            '{"summary":"Вопрос","sentiment":"Нейтральная",'
            '"key_points":["Только одна мысль"]}'
        )
        cases: list[tuple[list[str], str]] = [
            (
                ["{"],
                "Извлечение смысла: не удалось разобрать ответ модели как JSON.",
            ),
            (
                ['{"meaning":"","important_details":[]}'],
                "Извлечение смысла: ответ модели нарушает контракт. Проверьте поле «meaning».",
            ),
            (
                [extraction, '{"category":"unknown","intent":"Сбросить пароль"}'],
                "Классификация: ответ модели нарушает контракт. Проверьте поле «category».",
            ),
            (
                [extraction, classification, invalid_structuring],
                "Структурирование: ответ модели нарушает контракт. Проверьте поле «key_points».",
            ),
            (
                [extraction, classification, structuring, '{"final_answer":" "}'],
                "Ответ: ответ модели нарушает контракт. Проверьте поле «final_answer».",
            ),
            (
                [
                    extraction,
                    classification,
                    structuring,
                    answer,
                    '{"passed":true,"issues":["Есть замечание"]}',
                ],
                "Самопроверка: ответ модели нарушает контракт.",
            ),
        ]
        for replies, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic):
                code, stdout, stderr, requests = self.run_cli(
                    "Как сбросить пароль?", replies
                )
                self.assertEqual(code, 1)
                self.assertEqual(stdout, "")
                self.assertTrue(
                    stderr.endswith(f"ERROR llm_pipeline: {diagnostic}\n")
                )
                self.assertTrue(
                    stderr.startswith(
                        "INFO llm_pipeline: Извлечение смысла: запрос к модели.\n"
                    )
                )
                self.assertNotIn("Как сбросить пароль?", stderr)
                self.assertNotIn("local-test-key", stderr)
                for reply in replies:
                    self.assertNotIn(reply, stderr)
                self.assertEqual(len(requests), len(replies))

    def test_negative_verdict_returns_one_and_hides_result(self) -> None:
        response = RESPONSES["support_request.txt"]
        replies = _valid_replies(response)
        issue = "Ответ противоречит исходному тексту."
        replies[-1] = json.dumps(
            {"passed": False, "issues": [issue]}, ensure_ascii=False
        )

        text = (ROOT / "support_request.txt").read_text(encoding="utf-8")
        code, stdout, stderr, requests = self.run_cli(text, replies)

        self.assertEqual(code, 1)
        self.assertEqual(stdout, "")
        self.assertTrue(
            stderr.endswith(
                "INFO llm_pipeline: Самопроверка: passed=false.\n"
                f"ERROR llm_pipeline: Причина отказа: {issue}\n"
            )
        )
        self.assertNotIn(text, stderr)
        self.assertNotIn("local-test-key", stderr)
        for reply in replies:
            self.assertNotIn(reply, stderr)
        self.assertEqual(len(requests), 5)

    def run_cli(
        self, text: str, replies: list[str]
    ) -> tuple[object, str, str, list[_RequestBody]]:
        requests: list[_RequestBody] = []
        remaining = iter(replies)

        def reply(request: httpx.Request) -> httpx.Response:
            requests.append(_REQUEST_BODY.validate_json(request.content, strict=True))
            content = next(remaining)
            return httpx.Response(200, json={
                "choices": [{"message": {
                    "role": "assistant",
                    "content": content,
                }}],
            })

        def client(api_key: str, base_url: str) -> OpenAI:
            return OpenAI(
                api_key=api_key,
                base_url=base_url,
                http_client=httpx.Client(transport=httpx.MockTransport(reply), trust_env=False),
            )

        settings = {
            "DEEPSEEK_API_KEY": "local-test-key",
            "LLM_BASE_URL": "https://example.invalid/v1",
            "LLM_MODEL": "local-test-model",
        }
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.dict("os.environ", settings),
            patch("llm_pipeline.llm_client.load_dotenv"),
            patch("llm_pipeline.llm_client.OpenAI", client),
            patch("sys.stdin", io.StringIO(text)),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as exit_state,
        ):
            runpy.run_module("llm_pipeline.main", run_name="__main__", alter_sys=True)

        return exit_state.exception.code, stdout.getvalue(), stderr.getvalue(), requests
