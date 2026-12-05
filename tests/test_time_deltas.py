"""Spec 2.2 '+t' / '+t3': canonical UTC timestamps stored as differences, opt-in with time_deltas=True."""
import datetime
import random
import unittest

import jdogo
import jdogo._doc
from jdogo._doc import format_timestamp, parse_timestamp

UTC = datetime.timezone.utc
EPOCH = datetime.datetime(1970, 1, 1, tzinfo=UTC)


def iso(dt: datetime.datetime, millis: bool) -> str:
    # strftime('%Y') does not pad years before 1000 on every platform, so format by hand.
    s = f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}T{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}"
    return s + (f".{dt.microsecond // 1000:03d}Z" if millis else "Z")


NON_CANONICAL = [
    "2026-02-29T00:00:00Z",         # not a leap year
    "2026-11-31T00:00:00Z",         # no 31 November
    "2026-11-01T24:00:00Z",         # hour 24
    "2016-12-31T23:59:60Z",         # leap second
    "0000-01-01T00:00:00Z",         # year 0
    "2026-11-01T08:05:51z",         # lowercase z
    "2026-11-01T08:05:51+00:00",    # offset instead of Z
    "2026-11-01 08:05:51Z",         # space instead of T
    "2026-11-01T08:05:51.12Z",      # two fraction digits
    "2026-11-01T08:05:51.123456Z",  # six fraction digits
    "２026-11-01T08:05:51Z",    # non-ASCII digit
]

BAD_DOCS = [
    "@ts+t\n253402300800",      # 10000-01-01
    "@ts+t\n-62135596801",      # before 0001-01-01
    "@ts+t3\n253402300800000",
    "@ts+t\n~",                 # no nulls in a time column
    "@ts+t\n1\n^",              # no ditto mark either
    "@ts+t\n1.5",               # whole numbers only
    "@ts+t\nabc",
    "@ts^x+t\n1",               # cannot be combined with a prefix
    "@ts+t+\n1",
    "@ts+t^x\n1",
    "@ts+t4\n1",
    "@ts+tx\n1",
]


class TimeDeltaTests(unittest.TestCase):

    def test_default_output_is_unchanged(self):
        rows = [{"id": i, "ts": f"2026-11-01T08:0{i}:00Z"} for i in range(5)]
        self.assertNotIn("+t", jdogo.encode(rows))
        self.assertEqual(jdogo.encode(rows), jdogo._doc.encode(rows))

    def test_seconds_column(self):
        rows = [{"k": 1, "ts": "2026-11-01T08:05:51Z"}, {"k": 2, "ts": "2026-11-01T08:09:50Z"}]
        doc = jdogo.encode(rows, time_deltas=True)
        self.assertEqual(doc, "@k,ts+t\n1,1793520351\n2,239")
        self.assertEqual(jdogo.decode(doc), rows)

    def test_millisecond_column(self):
        rows = [{"t": "1970-01-01T00:00:00.000Z"}, {"t": "1970-01-01T00:00:01.500Z"}]
        doc = jdogo.encode(rows, time_deltas=True)
        self.assertEqual(doc, "@t+t3\n0\n1500")
        self.assertEqual(jdogo.decode(doc), rows)

    def test_values_are_unix_time_for_random_times(self):
        rnd = random.Random(1)
        lo = int((datetime.datetime(1, 1, 1, tzinfo=UTC) - EPOCH).total_seconds() * 1000)
        hi = int((datetime.datetime(9999, 12, 31, 23, 59, 59, 999000, tzinfo=UTC) - EPOCH).total_seconds() * 1000)
        for ms in [lo, hi, 0, -1] + [rnd.randint(lo, hi) for _ in range(20000)]:
            dt = EPOCH + datetime.timedelta(milliseconds=ms)
            self.assertEqual(parse_timestamp(iso(dt, True)), (3, ms))
            self.assertEqual(parse_timestamp(iso(dt, False)), (0, ms // 1000))
            self.assertEqual(format_timestamp(3, ms), iso(dt, True))
            self.assertEqual(format_timestamp(0, ms // 1000), iso(dt, False))

    def test_random_tables_round_trip(self):
        rnd = random.Random(7)
        for millis in (False, True):
            for _ in range(200):
                t = datetime.datetime(2026, 1, 1, tzinfo=UTC)
                rows = []
                for i in range(rnd.randint(2, 40)):
                    t += datetime.timedelta(milliseconds=rnd.randint(-10 ** 9, 10 ** 10))
                    rows.append({"i": i, "at": iso(t, millis), "note": rnd.choice(["a", "b, c", None])})
                doc = jdogo.encode(rows, time_deltas=True)
                self.assertIn("at+t3" if millis else "at+t", doc.splitlines()[0])
                self.assertEqual(jdogo.decode(doc), rows)

    def test_keyed_map_and_list_columns(self):
        v = {"u1": {"seen": "2026-01-01T00:00:00Z", "n": 1}, "u2": {"seen": "2026-01-01T00:01:00Z", "n": 2}}
        doc = jdogo.encode(v, time_deltas=True)
        self.assertTrue(doc.startswith("@{}seen+t"), doc)
        self.assertEqual(jdogo.decode(doc), v)
        orders = [{"id": i, "events": [{"at": f"2026-01-0{i + 1}T10:00:0{j}Z", "n": j} for j in range(3)]}
                  for i in range(3)]
        doc = jdogo.encode(orders, time_deltas=True)
        self.assertIn("at+t", doc)
        self.assertEqual(jdogo.decode(doc), orders)

    def test_non_canonical_values_keep_the_column_as_text(self):
        for bad in NON_CANONICAL:
            rows = [{"ts": "2026-01-01T00:00:00Z"}, {"ts": bad}, {"ts": "2026-01-02T00:00:00Z"}]
            doc = jdogo.encode(rows, time_deltas=True)
            self.assertNotIn("+t", doc, bad)
            self.assertEqual(jdogo.decode(doc), rows)

    def test_mixed_columns_keep_the_column_as_text(self):
        for col in (
            ["2026-01-01T00:00:00Z", "2026-01-01T00:00:00.000Z", "2026-01-02T00:00:00Z"],  # mixed precision
            ["2026-01-01T00:00:00Z", None, "2026-01-02T00:00:00Z"],
            ["2026-01-01T00:00:00Z", 5, "2026-01-02T00:00:00Z"],
        ):
            rows = [{"ts": v} for v in col]
            doc = jdogo.encode(rows, time_deltas=True)
            self.assertNotIn("+t", doc)
            self.assertEqual(jdogo.decode(doc), rows)
        rows = [{"ts": "2026-01-01T00:00:00Z"}, {"k": 1}, {"ts": "2026-01-02T00:00:00Z"}]
        self.assertEqual(jdogo.decode(jdogo.encode(rows, time_deltas=True)), rows)

    def test_reader_accepts_an_absent_cell(self):
        self.assertEqual(jdogo.decode("@k,ts+t\n1,100\n2,\n3,1"), [
            {"k": 1, "ts": "1970-01-01T00:01:40Z"}, {"k": 2}, {"k": 3, "ts": "1970-01-01T00:01:41Z"}])

    def test_reader_rejects_bad_time_columns(self):
        for doc in BAD_DOCS:
            with self.assertRaises(ValueError, msg=doc):
                jdogo._doc.decode(doc)


if __name__ == "__main__":
    unittest.main()
