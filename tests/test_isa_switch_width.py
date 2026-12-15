"""D1 M6. Check binary framing offline. Never submit this module to a driver."""
from dataclasses import asdict
import unittest

from synbit import rust_core
from synbit.isa import Program, pack


def switch_width(barriers):
    program = Program([pack("BARRIER")] * barriers + [pack("RET")],
                      [], 1, [], [], "u32")
    words = rust_core.request("spirv", program=asdict(program))
    offset = 5  # SPIR-V header
    while offset < len(words):
        width = words[offset] >> 16
        if words[offset] & 65535 == 251:  # OpSwitch
            return width
        if not width:
            raise ValueError("invalid word count before OpSwitch")
        offset += width
    raise ValueError("no OpSwitch in dispatch")


class SwitchWidth(unittest.TestCase):
    def test_last_encodable_width(self):
        self.assertEqual(switch_width(32765), 65535)

    def setUp(self):
        # Translation errors must not count as an expected assertion failure.
        if self._testMethodName == "test_switch_has_selector_and_default":
            self.width = switch_width(32766)

    @unittest.expectedFailure
    def test_switch_has_selector_and_default(self):
        # docs/ISA_SPEC.md M6. Even an empty switch needs three words.
        self.assertGreaterEqual(self.width, 3)
