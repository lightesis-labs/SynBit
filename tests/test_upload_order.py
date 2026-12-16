"""A block run takes a queue of its own, so its kernels do not wait for the default queue:
an input copied there must have arrived before the call that sends it returns."""
import unittest

import numpy as np
from machine import CARDS, needs_a_card

from synbit.blocks import Flow, put


@needs_a_card
class InputHasArrivedTest(unittest.TestCase):
    def check(self, send):
        flow = Flow("i32")
        for backend in CARDS:
            for turn in range(400):
                # New values every turn: card memory handed out again would hide a late copy otherwise.
                value = turn % 7 + 1
                data = np.full(200_000, value, np.int32)
                self.assertEqual(send(flow, data, backend), value * data.size, f"{backend}, turn {turn}")

    def test_a_host_array_given_to_a_block(self):
        self.check(lambda flow, data, backend: flow.reduce(data, "add", backend))

    def test_an_array_left_on_the_card_first(self):
        def send(flow, data, backend):
            with put(data, backend) as kept:
                return flow.reduce(kept, "add", backend)

        self.check(send)


if __name__ == "__main__":
    unittest.main()
