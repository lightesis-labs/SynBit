"""bench/card_check.py: passes on a working card and says so when something is wrong."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]
import card_check  # noqa: E402
from machine import needs  # noqa: E402
from synbit import rust_core  # noqa: E402


class CardCheck(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = os.path.join(folder.name, "report", "card_check.json")

    def run_main(self, *args):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = card_check.main(["--no-speed", "--out", self.out, *args])
        return code, printed.getvalue()

    def report(self):
        with open(self.out, encoding="utf-8") as f:
            return json.load(f)

    @needs("vulkan")
    def test_every_check_passes_on_this_machine(self):
        code, printed = self.run_main("--device", "0")
        self.assertEqual(code, 0, printed)
        checks = self.report()["cards"][0]["checks"]
        self.assertTrue(checks and set(checks.values()) == {"ok"}, checks)

    @needs("vulkan")
    def test_a_wrong_answer_is_reported_and_the_other_checks_still_run(self):
        real = rust_core.run

        def wrong(program, n, *args, **options):
            found = real(program, n, *args, **options)
            if options.get("backend") == "vulkan":  # the card's runs, not the expected values
                options["arrays"][-1][0] ^= 1
            return found

        with mock.patch.object(rust_core, "run", wrong):
            code, printed = self.run_main("--device", "0")
        self.assertEqual(code, 1, printed)
        checks = self.report()["cards"][0]["checks"]
        self.assertIn("differ", checks["float arithmetic"])
        self.assertEqual(checks["join two tables"], "ok")

    def test_machine_without_vulkan_or_card_is_not_a_pass(self):
        for devices in (rust_core.RustError("no loader"), []):
            def listed(op, **request):
                if isinstance(devices, Exception):
                    raise devices
                return devices

            with mock.patch.object(rust_core, "vulkan_resident", listed):
                code, printed = self.run_main()
            self.assertEqual(code, 2, printed)

    @needs("vulkan")
    def test_a_card_number_that_does_not_exist_is_refused(self):
        code, printed = self.run_main("--device", "1000")
        self.assertEqual(code, 2, printed)


if __name__ == "__main__":
    unittest.main()
