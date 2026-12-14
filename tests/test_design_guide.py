"""Run every Python block of the guides, top to bottom, one namespace per guide."""
import re
import unittest
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
GUIDES = ("THIET_KE_THUAT_TOAN.md", "CHO_AI_CODING.md")


class DesignGuide(unittest.TestCase):
    def test_examples_run(self):
        for name in GUIDES:
            blocks = re.findall(r"^```python\n(.*?)^```", (DOCS / name).read_text(encoding="utf-8"), re.S | re.M)
            self.assertTrue(blocks, name)
            names = {}
            for number, source in enumerate(blocks, 1):
                with self.subTest(guide=name, block=number):
                    exec(compile(source, f"{name}#{number}", "exec"), names)


if __name__ == "__main__":
    unittest.main()
