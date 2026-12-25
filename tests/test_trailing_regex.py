"""ground() strips a trailing "respond with only ..." instruction; the pattern must stay linear on long input."""
import time
import unittest

from jdogo._ai import ground


class TrailingRegexTest(unittest.TestCase):
    def test_same_results(self):
        self.assertEqual(
            ground("How many orders shipped? Respond with only the number.", "id"),
            "How many orders shipped? First list the id of every matching row, separated by commas. "
            "Then write a final line exactly: Count: <number>")
        self.assertEqual(ground("How many orders shipped   reply with only a number  ", "id").split(" First")[0],
                         "How many orders shipped?")

    def test_linear_on_long_input(self):
        for q in ["answer with only" + " " * 50000 + "x?y", " " * 50000 + "x", "How many" + "\t" * 50000]:
            t = time.perf_counter()
            ground(q, "id")
            self.assertLess(time.perf_counter() - t, 0.5, f"{len(q)}-character question")


if __name__ == "__main__":
    unittest.main()
