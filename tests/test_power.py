"""synbit/power.py: full speed during CPU runs, the program's own setting afterwards."""
import os
import unittest
from unittest import mock

from synbit import power


@unittest.skipUnless(power.current() is not None, "Windows power throttling cannot be read here")
class PowerTest(unittest.TestCase):
    def setting(self):
        found = power.current()
        return found.control, found.state

    def test_refused_while_runs_are_going_and_restored_after_the_last(self):
        before = self.setting()
        with power.full_speed():
            with power.full_speed():
                inside = self.setting()
            self.assertEqual(self.setting(), inside)  # one run still going
        self.assertEqual(self.setting(), before)
        if not before[0] & 1:
            self.assertEqual((inside[0] & 1, inside[1] & 1), (1, 0))

    def test_restored_after_a_failed_run(self):
        before = self.setting()
        with self.assertRaises(KeyError), power.full_speed():
            raise KeyError
        self.assertEqual(self.setting(), before)

    def test_off_switch(self):
        before = self.setting()
        with mock.patch.dict(os.environ, {"SYNBIT_CPU_FULL_SPEED": "0"}), power.full_speed():
            self.assertEqual(self.setting(), before)


if __name__ == "__main__":
    unittest.main()
