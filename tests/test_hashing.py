import hashlib
import os
import unittest

import numpy as np

try:                        # only the OpenSSL cross-checks need it
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
except ImportError:
    Cipher = None

from synbit import blocks, hashing, tables

needs_openssl = unittest.skipIf(Cipher is None, "the cryptography package is not installed")

LENGTHS = (0, 1, 3, 54, 55, 56, 57, 63, 64, 65, 119, 120, 128, 300)


def available(backend):
    try:
        hashing.sha256_many([b""], backend)
        return True
    except Exception:
        return False


# "ref" is the Python interpreter of the kernel language: the independent reference
BACKENDS = [b for b in ("ref", "cpu", "gpu", "vulkan") if available(b)]
CARDS = [b for b in BACKENDS if b in blocks.CARDS]


def chacha_reference(data, key, nonce, counter):
    cipher = Cipher(algorithms.ChaCha20(key, counter.to_bytes(4, "little") + nonce), mode=None)
    return cipher.encryptor().update(data)


def aes_reference(data, key, iv):
    return Cipher(algorithms.AES(key), modes.CTR(iv)).encryptor().update(data)


class Sha256Test(unittest.TestCase):
    def test_every_padding_edge_matches_hashlib_on_every_backend(self):
        rng = np.random.default_rng(1)
        messages = [rng.integers(0, 256, n, dtype=np.uint8).tobytes() for n in LENGTHS]
        want = np.array([list(hashlib.sha256(m).digest()) for m in messages], np.uint8)
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                np.testing.assert_array_equal(hashing.sha256_many(messages, backend), want)

    def test_known_digests(self):
        got = hashing.sha256_many([b"", b"abc"], BACKENDS[0])
        self.assertEqual(got[0].tobytes().hex(),
                         "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        self.assertEqual(got[1].tobytes().hex(),
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_a_2d_array_gives_the_same_digests_as_a_list(self):
        rng = np.random.default_rng(2)
        for length in (0, 31, 32, 55, 56, 64, 100):
            rows = rng.integers(0, 256, (20, length), dtype=np.uint8)
            want = np.array([list(hashlib.sha256(r.tobytes()).digest()) for r in rows], np.uint8)
            with self.subTest(length=length):
                np.testing.assert_array_equal(hashing.sha256_many(rows, "cpu"), want)
                np.testing.assert_array_equal(hashing.sha256_many([r.tobytes() for r in rows], "cpu"), want)

    def test_no_messages_gives_an_empty_result(self):
        self.assertEqual(hashing.sha256_many([], "cpu").shape, (0, 32))

    def test_a_mix_of_short_and_long_messages_in_one_call(self):
        messages = [b"x" * n for n in (1000, 0, 5, 64, 2000, 55)]
        want = np.array([list(hashlib.sha256(m).digest()) for m in messages], np.uint8)
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                np.testing.assert_array_equal(hashing.sha256_many(messages, backend), want)

    def test_words_already_on_a_card_are_hashed_there(self):
        rng = np.random.default_rng(3)
        for backend in CARDS:
            for length in (32, 61, 64):
                rows = rng.integers(0, 256, (50, length), dtype=np.uint8)
                packed = np.zeros((50, (length + 3) // 4 * 4), np.uint8)
                packed[:, :length] = rows
                words = blocks.put(hashing.to_words(packed.ravel()), backend)
                result = hashing.sha256_device(words, length)
                self.assertIsInstance(result, blocks.DeviceArray)
                digest = result.get().astype(">u4").view(np.uint8).reshape(50, 32)
                want = np.array([list(hashlib.sha256(r.tobytes()).digest()) for r in rows], np.uint8)
                with self.subTest(backend=backend, length=length):
                    np.testing.assert_array_equal(digest, want)

    def test_too_few_words_are_refused(self):
        with self.assertRaises(ValueError):
            hashing.sha256_device(np.zeros(7, np.uint32), 32, count=1, backend="cpu")

    def test_sha256_u32_and_reused_out_on_card(self):
        rng = np.random.default_rng(4)
        raw = rng.integers(0, 2**32, 64, dtype=np.uint32)
        want = np.array([int.from_bytes(hashlib.sha256(int(x).to_bytes(4, "little")).digest()[:4], "big")
                         for x in raw], np.uint32)
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                got = hashing.sha256_u32_device(raw, 4, backend=backend)
                np.testing.assert_array_equal(np.asarray(got), want)
        for backend in CARDS:
            with self.subTest(card=backend):
                words = blocks.put(raw, backend)
                out = blocks.put(np.zeros(64, np.uint32), backend)
                got = hashing.sha256_u32_device(words, 4, out=out)
                self.assertIs(got, out)
                np.testing.assert_array_equal(got.get(), want)
                with self.assertRaises(ValueError):
                    hashing.sha256_u32_device(words, 4, out=blocks.put(np.zeros(8, np.uint32), backend))

    def test_chain_hash_group_by_and_encrypt_stays_on_card(self):
        rng = np.random.default_rng(5)
        raw_ids = rng.integers(0, 12, 200, dtype=np.uint32)
        vals = rng.integers(1, 50, 200, dtype=np.int32)
        key, nonce = os.urandom(32), os.urandom(12)
        for backend in CARDS:
            with self.subTest(backend=backend):
                dev_ids = blocks.put(raw_ids, backend)
                dev_vals = blocks.put(vals, backend)
                hidden = hashing.speck32_device(dev_ids, SPECK_KEY)
                grouped = tables.group_by(hidden, dev_vals, ("add",), backend=backend)
                enc_totals = hashing.chacha20_device(grouped["add"], key, nonce)
                self.assertIsInstance(enc_totals, blocks.DeviceArray)
                dec = np.frombuffer(hashing.to_bytes(hashing.chacha20_device(enc_totals, key, nonce),
                                                     len(grouped["add"]) * 4), np.int32)
                ids = on_host(hashing.speck32_device(grouped["key"], SPECK_KEY, inverse=True, backend=backend))
                want = {int(i): int(vals[raw_ids == i].sum()) for i in np.unique(raw_ids)}
                self.assertEqual(dict(zip(ids.tolist(), dec.tolist())), want)


class ChaCha20Test(unittest.TestCase):
    @needs_openssl
    def test_matches_openssl_for_odd_lengths_and_counters_on_every_backend(self):
        key, nonce = os.urandom(32), os.urandom(12)
        for backend in BACKENDS:
            for size in (1, 63, 64, 65, 129, 700):
                for counter in (0, 1, 0xFFFFFF00):
                    data = os.urandom(size)
                    with self.subTest(backend=backend, size=size, counter=counter):
                        self.assertEqual(hashing.chacha20_xor(data, key, nonce, counter, backend),
                                         chacha_reference(data, key, nonce, counter))

    def test_rfc_8439_encryption_vector(self):
        # RFC 8439 section 2.4.2: the sunscreen message, counter 1 (first 16 ciphertext bytes).
        key = bytes(range(32))
        nonce = bytes.fromhex("000000000000004a00000000")
        text = (b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for "
                b"the future, sunscreen would be it.")
        got = hashing.chacha20_xor(text, key, nonce, 1, "cpu")
        self.assertEqual(got[:16].hex(), "6e2e359a2568f98041ba0728dd0d6981")
        self.assertEqual(hashing.chacha20_xor(got, key, nonce, 1, "cpu"), text)

    @needs_openssl
    def test_data_on_a_card_stays_there_and_round_trips(self):
        key, nonce, data = os.urandom(32), os.urandom(12), os.urandom(4096)
        for backend in CARDS:
            words = blocks.put(hashing.to_words(data), backend)
            once = hashing.chacha20_device(words, key, nonce, 7)
            self.assertIsInstance(once, blocks.DeviceArray)
            with self.subTest(backend=backend):
                self.assertEqual(hashing.to_bytes(once, len(data)), chacha_reference(data, key, nonce, 7))
                self.assertEqual(hashing.to_bytes(hashing.chacha20_device(once, key, nonce, 7), len(data)), data)

    def test_empty_data(self):
        self.assertEqual(hashing.chacha20_xor(b"", bytes(32), bytes(12), 0, "cpu"), b"")

    def test_wrong_sizes_and_a_wrapping_counter_are_refused(self):
        with self.assertRaises(ValueError):
            hashing.chacha20_xor(b"x", bytes(31), bytes(12))
        with self.assertRaises(ValueError):
            hashing.chacha20_xor(b"x", bytes(32), bytes(8))
        with self.assertRaises(ValueError):
            hashing.chacha20_xor(bytes(130), bytes(32), bytes(12), (1 << 32) - 2)


SPECK_KEY = bytes.fromhex("1918111009080100")


def speck_reference(word, key):
    """Speck32/64 written from the paper's description, one word at a time."""
    mask = 0xFFFF
    l, k = [int.from_bytes(key[i:i + 2], "big") for i in (4, 2, 0)], int.from_bytes(key[6:8], "big")
    x, y = word >> 16, word & mask
    for i in range(22):
        x = ((((x >> 7) | (x << 9)) & mask) + y) & mask ^ k
        y = (((y << 2) | (y >> 14)) & mask) ^ x
        l.append(((k + (((l[i] >> 7) | (l[i] << 9)) & mask)) & mask) ^ i)
        k = (((k << 2) | (k >> 14)) & mask) ^ l[-1]
    return (x << 16) | y


def on_host(array):
    return array.get() if isinstance(array, blocks.DeviceArray) else np.asarray(array)


class Speck32Test(unittest.TestCase):
    def test_published_vector_and_inverse_on_every_backend(self):
        # Beaulieu et al., "The SIMON and SPECK Families of Lightweight Block Ciphers", Speck32/64.
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                hidden = on_host(hashing.speck32_device(np.array([0x6574694C], np.uint32), SPECK_KEY,
                                                        backend=backend))
                self.assertEqual(int(hidden[0]), 0xA86842F2)
                back = on_host(hashing.speck32_device(hidden, SPECK_KEY, inverse=True, backend=backend))
                self.assertEqual(int(back[0]), 0x6574694C)

    def test_matches_the_reference_and_round_trips_on_every_backend(self):
        rng = np.random.default_rng(8)
        words = rng.integers(0, 2**32, 300, dtype=np.uint32)
        key = rng.bytes(8)
        want = np.array([speck_reference(int(w), key) for w in words], np.uint32)
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                got = on_host(hashing.speck32_device(words, key, backend=backend))
                np.testing.assert_array_equal(got, want)
                back = on_host(hashing.speck32_device(got, key, inverse=True, backend=backend))
                np.testing.assert_array_equal(back, words)

    def test_never_merges_keys_where_a_32_bit_hash_does(self):
        keys = np.arange(1 << 20, dtype=np.uint32)
        for backend in CARDS:
            with self.subTest(backend=backend):
                on_card = blocks.put(keys, backend)
                hashed = np.unique(hashing.sha256_u32_device(on_card, 4).get()).size
                self.assertLess(hashed, keys.size)            # the birthday bound: ~128 pairs merge
                hidden = hashing.speck32_device(on_card, SPECK_KEY)
                self.assertEqual(len(tables.group_by(hidden, backend=backend)["key"]), keys.size)

    def test_reused_out_empty_input_and_a_wrong_key_size(self):
        for backend in CARDS:
            with self.subTest(backend=backend):
                words = blocks.put(np.arange(10, dtype=np.uint32), backend)
                out = blocks.put(np.zeros(10, np.uint32), backend)
                self.assertIs(hashing.speck32_device(words, SPECK_KEY, out=out), out)
                with self.assertRaises(ValueError):
                    hashing.speck32_device(words, SPECK_KEY, out=blocks.put(np.zeros(4, np.uint32), backend))
        self.assertEqual(len(hashing.speck32_device(np.zeros(0, np.uint32), SPECK_KEY, backend="cpu")), 0)
        with self.assertRaises(ValueError):
            hashing.speck32_device(np.zeros(1, np.uint32), bytes(16), backend="cpu")


class AesCtrTest(unittest.TestCase):
    @needs_openssl
    def test_matches_openssl_for_every_key_size_on_every_backend(self):
        for backend in BACKENDS:
            for key_size in (16, 24, 32):
                for size in (1, 15, 16, 17, 333):
                    key, iv, data = os.urandom(key_size), os.urandom(16), os.urandom(size)
                    with self.subTest(backend=backend, key=key_size, size=size):
                        self.assertEqual(hashing.aes_ctr_xor(data, key, iv, backend), aes_reference(data, key, iv))

    @needs_openssl
    def test_counter_carries_across_words_and_wraps_at_128_bits(self):
        key, data = os.urandom(16), os.urandom(100)
        for iv in (bytes(12) + b"\xff" * 4, bytes(8) + b"\xff" * 8, b"\xff" * 16):
            for backend in BACKENDS:
                with self.subTest(iv=iv.hex(), backend=backend):
                    self.assertEqual(hashing.aes_ctr_xor(data, key, iv, backend), aes_reference(data, key, iv))

    def test_fips_197_aes_128_block(self):
        # FIPS 197 appendix C.1: CTR with a counter block equal to the plaintext and zero data
        # gives the block cipher output itself.
        key = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
        block = bytes.fromhex("00112233445566778899aabbccddeeff")
        self.assertEqual(hashing.aes_ctr_xor(bytes(16), key, block, "cpu").hex(),
                         "69c4e0d86a7b0430d8cdb78070b4c55a")

    @needs_openssl
    def test_data_on_a_card_stays_there(self):
        key, iv, data = os.urandom(32), os.urandom(16), os.urandom(5000)
        for backend in CARDS:
            result = hashing.aes_ctr_device(blocks.put(hashing.to_words(data), backend), key, iv)
            self.assertIsInstance(result, blocks.DeviceArray)
            with self.subTest(backend=backend):
                self.assertEqual(hashing.to_bytes(result, len(data)), aes_reference(data, key, iv))

    def test_wrong_sizes_are_refused(self):
        with self.assertRaises(ValueError):
            hashing.aes_ctr_xor(b"x", bytes(20), bytes(16))
        with self.assertRaises(ValueError):
            hashing.aes_ctr_xor(b"x", bytes(16), bytes(12))
        self.assertEqual(hashing.aes_ctr_xor(b"", bytes(16), bytes(16), "cpu"), b"")


if __name__ == "__main__":
    unittest.main()
