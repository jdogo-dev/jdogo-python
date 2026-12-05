import os
import json
import unittest
from jdogo._doc import encode, decode

class TestCrossLanguageConformance(unittest.TestCase):
    def test_conformance_vectors(self):
        spec_path = os.path.join(os.path.dirname(__file__), "..", "spec", "fixtures", "conformance_tests.json")
        with open(spec_path, "r", encoding="utf-8") as f:
            vectors = json.load(f)

        self.assertGreaterEqual(len(vectors), 5)
        for vec in vectors:
            with self.subTest(vector_id=vec["id"]):
                data = vec["data"]
                wire = encode(data)
                self.assertIsInstance(wire, str)
                self.assertTrue(wire.startswith("@") or wire.startswith("[") or wire.startswith("{"))
                decoded = decode(wire)
                self.assertEqual(data, decoded)

    def test_java_wire_vectors_decode(self):
        """Payloads written by the Java encoder (hybrid rows, affixes, constants, nested headers) decode to the same data."""
        spec_path = os.path.join(os.path.dirname(__file__), "..", "spec", "fixtures", "conformance_wire_vectors.json")
        with open(spec_path, "r", encoding="utf-8") as f:
            vectors = json.load(f)
        self.assertGreaterEqual(len(vectors), 5)
        self.assertTrue(any(v["wire"].startswith("@:") for v in vectors))
        for vec in vectors:
            with self.subTest(vector_id=vec["id"]):
                self.assertEqual(vec["data"], decode(vec["wire"]))

if __name__ == "__main__":
    unittest.main()
