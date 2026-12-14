import hashlib
import unittest

import numpy as np

from synbit.naming import BLOCK_WORDS, name_array


def expected_name(dtype, words):
    blocks = (words[i:i + BLOCK_WORDS] for i in range(0, words.size, BLOCK_WORDS))
    return hashlib.sha256(dtype.encode() + b"".join(hashlib.sha256(b.tobytes()).digest() for b in blocks)).hexdigest()


class NameArray(unittest.TestCase):
    def test_copy_and_name_around_block_edges(self):
        rng = np.random.default_rng(2026)
        for size in (0, 1, BLOCK_WORDS - 1, BLOCK_WORDS, BLOCK_WORDS + 1, 5 * BLOCK_WORDS + 7):
            words = rng.integers(0, 1 << 32, size, dtype=np.uint32)
            out, digest = name_array("u32", words)
            np.testing.assert_array_equal(out, words)
            self.assertFalse(np.shares_memory(out, words))
            self.assertEqual(digest, expected_name("u32", words))

    def test_without_copy_and_strided_input(self):
        words = np.arange(6 * BLOCK_WORDS, dtype=np.uint32)
        same, digest = name_array("i32", words, copy=False)
        self.assertIs(same, words)
        self.assertEqual(digest, expected_name("i32", words))
        out, digest = name_array("i32", words[::2])
        np.testing.assert_array_equal(out, words[::2])
        self.assertEqual(digest, expected_name("i32", words[::2].copy()))

    def test_name_depends_on_type_content_and_length(self):
        words = np.zeros(2 * BLOCK_WORDS, np.uint32)
        changed = words.copy()
        changed[-1] = 1
        names = {name_array(*case)[1] for case in (
            ("i32", words), ("f32", words), ("i32", changed), ("i32", words[:-1]), ("i32", words[:BLOCK_WORDS]))}
        self.assertEqual(len(names), 5)


if __name__ == "__main__":
    unittest.main()
