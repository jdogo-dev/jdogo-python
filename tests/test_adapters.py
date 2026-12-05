import jdogo
import jdogo._doc
import unittest
from jdogo._adapters import (
    JDogoDocumentCompressor,
    JDogoOutputParser,
    jdogo_tool,
    from_dataframe,
    dataframe_to_schema_card,
    JDogoAccessor
)

class MockDataFrame:
    def __init__(self, records):
        self._records = records

    def to_dict(self, orient=None):
        if orient == "records" or orient is None:
            return [dict(r) for r in self._records]
        return {k: [r[k] for r in self._records] for k in self._records[0]}

class TestAdapters(unittest.TestCase):

    def setUp(self):
        self.sample_records = [
            {"dept": "Engineering", "salary": 150000, "active": True},
            {"dept": "Engineering", "salary": 90000, "active": True},
            {"dept": "Sales", "salary": 110000, "active": False}
        ]
        self.df = MockDataFrame(self.sample_records)

    def test_dataframe_to_schema_card(self):
        card = dataframe_to_schema_card(self.df)
        self.assertIn("Table: 3 rows", card)
        self.assertIn("dept", card)
        self.assertIn("salary", card)
        self.assertIn("active", card)

    def test_jdogo_accessor(self):
        accessor = JDogoAccessor(self.df)
        card = accessor.schema_card()
        self.assertIn("Table: 3 rows", card)

        encoded = accessor.encode(mode="doc")
        self.assertIn("@dept,salary,active", encoded)

        typed_enc = accessor.encode(mode="typed")
        # Typed JDogo is the document with the '!JDOGO/2 @doc' line, as Java writes it
        self.assertTrue(typed_enc.startswith("!JDOGO/2 @doc\n@dept,salary,active"))
        self.assertEqual(jdogo.decode(typed_enc), jdogo._doc.decode(encoded))

        def mock_llm(prompt):
            return "sum(salary) where active = true"

        res = accessor.ask("What is total salary for active employees?", mock_llm)
        self.assertEqual(res.route, "compute")
        self.assertEqual(res.answer, 240000.0)

    def test_document_compressor_schema_card(self):
        compressor = JDogoDocumentCompressor(mode="schema_card", include_instruction=True)
        docs = [
            {"page_content": "Doc 1", "metadata": {"dept": "Legal", "active": True}},
            {"page_content": "Doc 2", "metadata": {"dept": "Legal", "active": False}}
        ]
        compressed = compressor.compress_documents(docs)
        self.assertIn("NEED_ROWS", compressed)
        self.assertIn("Table: 2 rows", compressed)

    def test_document_compressor_compact(self):
        compressor = JDogoDocumentCompressor(mode="compact", include_instruction=False)
        docs = [{"name": "Item A", "score": 90}, {"name": "Item B", "score": 85}]
        compressed = compressor.compress_documents(docs)
        self.assertTrue(compressed.startswith("@name,score"))

    def test_jdogo_tool_decorator(self):
        @jdogo_tool
        def fetch_users():
            return [{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}]

        res = fetch_users()
        self.assertTrue(res.startswith("@id") and ",name" in res.split("\n")[0], res)  # small tables keep plain ids, as Java does

    def test_output_parser(self):
        parser = JDogoOutputParser(fields=["id", "name"])
        raw_text = "```\n@id,name\n1|Alice\n2|Bob\n```"
        parsed = parser.parse(raw_text)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["name"], "Alice")

if __name__ == "__main__":
    unittest.main()
