"""The CLI exits quietly when the reader closes the pipe early (`jdogo compact big.json | head`)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest


class CliClosedPipeTest(unittest.TestCase):
    def test_exits_cleanly_when_pipe_closes(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "rows.json")
            with open(path, "w") as f:
                json.dump([{"id": i, "name": "row %d" % i, "note": "x" * 40} for i in range(50000)], f)
            proc = subprocess.Popen([sys.executable, "-m", "jdogo.cli", "compact", path],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            proc.stdout.read(64)
            proc.stdout.close()
            _, err = proc.communicate(timeout=60)
            self.assertEqual(proc.returncode, 0, err.decode())
            self.assertNotIn(b"BrokenPipeError", err)


if __name__ == "__main__":
    unittest.main()
