"""Run every Python block of docs/THIET_KE_THUAT_TOAN.md, top to bottom, in one namespace."""
import re
import unittest
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "THIET_KE_THUAT_TOAN.md"


class DesignGuide(unittest.TestCase):
    def test_examples_run(self):
        blocks = re.findall(r"^```python\n(.*?)^```", GUIDE.read_text(encoding="utf-8"), re.S | re.M)
        self.assertTrue(blocks)
        names = {}
        for number, source in enumerate(blocks, 1):
            with self.subTest(block=number):
                exec(compile(source, f"{GUIDE.name}#{number}", "exec"), names)


if __name__ == "__main__":
    unittest.main()
