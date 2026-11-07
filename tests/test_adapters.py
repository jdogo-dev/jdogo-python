import unittest
from jdogo import JDogoDocumentCompressor, JDogoOutputParser, wrap_tool_function

class MockLangChainDocument:
    def __init__(self, page_content, metadata=None):
        self.page_content = page_content
        self.metadata = metadata or {}

class TestJDogoAdapters(unittest.TestCase):

    def test_document_compressor_with_dicts(self):
        docs = [
            {"id": 1, "title": "Doc A", "score": 0.95},
            {"id": 2, "title": "Doc B", "score": 0.88}
        ]
        compressor = JDogoDocumentCompressor(mode="compact", include_instruction=True)
        compressed = compressor.compress_documents(docs)
        self.assertIn("@id,title,score", compressed)
        self.assertIn("1|Doc A|0.95", compressed)
        self.assertIn("[Retrieved Context]:", compressed)

    def test_document_compressor_with_langchain_objects(self):
        docs = [
            MockLangChainDocument("Paris is the capital of France.", {"source": "geo.txt", "id": 101}),
            MockLangChainDocument("Berlin is the capital of Germany.", {"source": "geo.txt", "id": 102})
        ]
        compressor = JDogoDocumentCompressor(mode="compact", include_instruction=False)
        compressed = compressor.compress_documents(docs)
        self.assertIn("@content,source,id", compressed)
        self.assertIn("Paris is the capital of France.|geo.txt|101", compressed)
        self.assertNotIn("[Retrieved Context]:", compressed)

    def test_output_parser_format_instructions(self):
        parser = JDogoOutputParser(fields=["name", "price", "category"])
        instructions = parser.get_format_instructions()
        self.assertIn("@name,price,category", instructions)
        self.assertIn("separated by '|'", instructions)

    def test_output_parser_parse_clean(self):
        parser = JDogoOutputParser()
        llm_response = "@name,price,in_stock\nLaptop|1200|true\nMouse|25|true"
        parsed = parser.parse(llm_response)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["name"], "Laptop")
        self.assertEqual(parsed[0]["price"], 1200)
        self.assertEqual(parsed[0]["in_stock"], True)
        self.assertEqual(parsed[1]["name"], "Mouse")

    def test_output_parser_parse_with_markdown_fences(self):
        parser = JDogoOutputParser()
        llm_response = "```\n@id,status\n1|active\n2|pending\n```"
        parsed = parser.parse(llm_response)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["id"], 1)
        self.assertEqual(parsed[0]["status"], "active")

    def test_wrap_tool_function(self):
        @wrap_tool_function
        def query_database(query: str):
            return [
                {"user_id": 42, "role": "admin", "active": True},
                {"user_id": 43, "role": "editor", "active": False}
            ]

        result = query_database("SELECT * FROM users")
        self.assertIn("@user_id,role,active", result)
        self.assertIn("42|admin|true", result)
        self.assertIn("43|editor|false", result)

if __name__ == "__main__":
    unittest.main()
