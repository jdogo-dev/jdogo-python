"""on_receipt: a listener sees every optimize() receipt and can never break optimize()."""
import unittest
import warnings

import jdogo


ROWS = [{"id": i, "name": "user %d" % i, "active": i % 2 == 0} for i in range(40)]


class OnReceiptTest(unittest.TestCase):
    def test_listener_gets_each_receipt(self):
        seen = []
        stop = jdogo.on_receipt(seen.append)
        try:
            text, receipt = jdogo.optimize(ROWS)
            jdogo.optimize([{"a": 1}])
        finally:
            stop()
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0], receipt)
        self.assertEqual(seen[1]["chosen"], "json")

    def test_listener_gets_a_copy(self):
        stop = jdogo.on_receipt(lambda r: r["candidates"].clear())
        try:
            _, receipt = jdogo.optimize(ROWS)
        finally:
            stop()
        self.assertTrue(receipt["candidates"])

    def test_remove_stops_calls(self):
        seen = []
        stop = jdogo.on_receipt(seen.append)
        stop()
        stop()  # removing twice is harmless
        jdogo.optimize(ROWS)
        self.assertEqual(seen, [])

    def test_failing_listener_does_not_break_optimize(self):
        def boom(_):
            raise RuntimeError("metrics backend down")
        stop = jdogo.on_receipt(boom)
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                text, receipt = jdogo.optimize(ROWS)
        finally:
            stop()
        self.assertEqual(jdogo.decode(text), ROWS)
        self.assertTrue(any("metrics backend down" in str(x.message) for x in w))

    def test_needs_a_callable(self):
        with self.assertRaises(TypeError):
            jdogo.on_receipt("not a function")


if __name__ == "__main__":
    unittest.main()
