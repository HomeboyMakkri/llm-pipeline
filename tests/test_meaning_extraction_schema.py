import unittest

from pydantic import ValidationError

from llm_pipeline.schemas import MeaningExtraction


class MeaningExtractionSchemaTest(unittest.TestCase):
    def test_accepts_meaning_with_details(self) -> None:
        payload = {
            "meaning": "Автор просит помочь восстановить доступ к аккаунту.",
            "important_details": ["Ошибка возникает после смены пароля."],
        }

        result = MeaningExtraction.model_validate(payload)

        self.assertEqual(result.meaning, payload["meaning"])
        self.assertEqual(result.important_details, payload["important_details"])

    def test_accepts_empty_details(self) -> None:
        result = MeaningExtraction.model_validate(
            {"meaning": "Короткое сообщение без деталей.", "important_details": []}
        )

        self.assertEqual(result.important_details, [])

    def test_rejects_invalid_extractions(self) -> None:
        cases: tuple[tuple[dict[str, object], tuple[str | int, ...]], ...] = (
            ({"important_details": []}, ("meaning",)),
            ({"meaning": "", "important_details": []}, ("meaning",)),
            ({"meaning": " \t\n", "important_details": []}, ("meaning",)),
            ({"meaning": 42, "important_details": []}, ("meaning",)),
            ({"meaning": None, "important_details": []}, ("meaning",)),
            ({"meaning": "Смысл текста"}, ("important_details",)),
            (
                {"meaning": "Смысл текста", "important_details": "Деталь"},
                ("important_details",),
            ),
            ({"meaning": "Смысл текста", "important_details": None}, ("important_details",)),
            ({"meaning": "Смысл текста", "important_details": [""]}, ("important_details", 0)),
            (
                {"meaning": "Смысл текста", "important_details": ["  "]},
                ("important_details", 0),
            ),
            (
                {"meaning": "Смысл текста", "important_details": ["Деталь", 42]},
                ("important_details", 1),
            ),
        )
        for payload, location in cases:
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError) as raised:
                    MeaningExtraction.model_validate(payload)
                self.assertEqual(raised.exception.errors()[0]["loc"], location)
