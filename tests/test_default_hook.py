"""encode(default=...) and jdogo.json_default: application types, as json.dumps(default=...) handles them."""
import dataclasses
import datetime
import decimal
import enum
import json
import os
import pathlib
import sys
import unittest
import uuid

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import jdogo  # noqa: E402


class Color(enum.Enum):
    RED = "red"


@dataclasses.dataclass
class Point:
    x: int
    when: datetime.date


class DefaultHook(unittest.TestCase):
    def test_without_default_other_types_are_rejected(self):
        with self.assertRaises(jdogo.EncodeError):
            jdogo.encode({"d": datetime.date(2026, 1, 2)})

    def test_json_default_converts_application_types(self):
        value = {
            "points": [Point(1, datetime.date(2026, 1, 2)), Point(2, datetime.date(2026, 1, 3))],
            "color": Color.RED,
            "at": datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc),
            "price": decimal.Decimal("19.99"),
            "big": decimal.Decimal("12345678901234567.891"),
            "count": decimal.Decimal("3"),
            "id": uuid.UUID(int=1),
            "tags": {"b", "a"},
            "raw": b"hi",
            "path": pathlib.PurePosixPath("/tmp/x"),
        }
        expected = json.loads(json.dumps(value, default=jdogo.json_default))
        self.assertEqual(jdogo.decode(jdogo.encode(value, default=jdogo.json_default)), expected)
        self.assertEqual(expected["big"], "12345678901234567.891")  # digits kept, never rounded
        self.assertEqual(expected["price"], 19.99)
        self.assertEqual(expected["count"], 3)
        self.assertEqual(expected["tags"], ["a", "b"])

    def test_every_mode_and_dump_take_default(self):
        for mode in ("compact", "readable", "typed"):
            text = jdogo.encode([Point(1, datetime.date(2026, 1, 2))], mode=mode, default=jdogo.json_default)
            self.assertEqual(jdogo.decode(text), [{"x": 1, "when": "2026-01-02"}])

    def test_pydantic_models(self):
        try:
            import pydantic
        except ImportError:
            self.skipTest("pydantic is not installed")

        class M(pydantic.BaseModel):
            id: int
            at: datetime.date

        self.assertEqual(jdogo.decode(jdogo.encode([M(id=1, at=datetime.date(2026, 1, 2))], default=jdogo.json_default)),
                         [{"id": 1, "at": "2026-01-02"}])

    def test_a_default_that_gives_up_is_an_encode_error(self):
        with self.assertRaises(jdogo.EncodeError):
            jdogo.encode({"x": object()}, default=jdogo.json_default)
        with self.assertRaises(jdogo.EncodeError):
            jdogo.encode({"x": object()}, default=lambda v: v)

    def test_custom_default(self):
        self.assertEqual(jdogo.decode(jdogo.encode({"s": {3, 1}}, default=sorted)), {"s": [1, 3]})


if __name__ == "__main__":
    unittest.main()
