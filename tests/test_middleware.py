import unittest
from jdogo._middleware import (
    is_jdogo_media_type,
    parse_jdogo_body,
    format_jdogo_body,
    jdogo_response,
    APPLICATION_JDOGO,
)

class TestMiddleware(unittest.TestCase):

    def test_media_type_detection(self):
        self.assertTrue(is_jdogo_media_type("application/jdogo"))
        self.assertTrue(is_jdogo_media_type("application/jdogo+compact; charset=utf-8"))
        self.assertTrue(is_jdogo_media_type("application/jdogo+typed"))
        self.assertFalse(is_jdogo_media_type("application/json"))
        self.assertFalse(is_jdogo_media_type(None))

    def test_parse_and_format_body(self):
        data = [{"id": 101, "status": "active"}, {"id": 102, "status": "pending"}]
        formatted = format_jdogo_body(data)
        self.assertIn("@id,status", formatted)  # 2.x document; two rows keep plain ids, as Java does

        parsed = parse_jdogo_body(formatted.encode("utf-8"), APPLICATION_JDOGO)
        self.assertEqual(parsed, data)

    def test_jdogo_response_helper(self):
        data = [{"name": "Server", "port": 8080}]
        body, headers, status = jdogo_response(data)
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("application/jdogo"))
        self.assertEqual(headers["X-Serialized-By"], "JDogo-2.0")
        self.assertIn("@name,port", body)

if __name__ == "__main__":
    unittest.main()
