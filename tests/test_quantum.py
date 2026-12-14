"""Bo mo phong luong tu: dung ve vat ly, trung tung bit giua moi backend, bat loi dau vao."""
import unittest

import numpy as np

from machine import BACKENDS, CARDS, needs
from synbit import quantum
from synbit.quantum import H, X, Y, Z, S, T, StateVector, rx, ry, rz, phase

FAST = ("numpy",) + BACKENDS  # "python" rat cham, chi thu mach nho


def random_unitary(rng):
    z = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def random_circuit(qubits, gates, seed):
    """Danh sach (ma tran, target, controls): cong ngau nhien, co dieu khien 0-2 qubit."""
    rng = np.random.default_rng(seed)
    steps = []
    for _ in range(gates):
        order = rng.permutation(qubits)
        k = int(rng.integers(0, min(3, qubits)))
        steps.append((random_unitary(rng), int(order[0]), [int(c) for c in order[1:1 + k]]))
    return steps


def bits(a):
    return np.ascontiguousarray(a).view(np.uint32)


class Physics(unittest.TestCase):
    """Ket qua biet truoc bang ly thuyet, kiem tren ban doi chieu NumPy va tren GPU."""

    def each(self, qubits):
        for backend in ("numpy",) + tuple(card for card in CARDS if card == "gpu"):
            with self.subTest(backend=backend), StateVector(qubits, backend) as s:
                yield s

    def test_starts_in_zero_state(self):
        for s in self.each(3):
            np.testing.assert_array_equal(s.probabilities(), [1, 0, 0, 0, 0, 0, 0, 0])

    def test_x_flips_and_qubit_zero_is_lowest_bit(self):
        for s in self.each(3):
            s.apply(X, 1)
            np.testing.assert_array_equal(s.probabilities(), np.eye(8)[2])

    def test_hadamard_everywhere_gives_uniform(self):
        for s in self.each(4):
            for q in range(4):
                s.apply(H, q)
            np.testing.assert_allclose(s.probabilities(), np.full(16, 1 / 16), atol=1e-6)

    def test_bell_state_and_interference(self):
        for s in self.each(2):
            s.apply(H, 0).apply(X, 1, controls=[0])
            np.testing.assert_allclose(s.probabilities(), [0.5, 0, 0, 0.5], atol=1e-6)
            s.apply(X, 1, controls=[0]).apply(H, 0)  # nguoc lai: bien do triet tieu, ve |00>
            np.testing.assert_allclose(s.probabilities(), [1, 0, 0, 0], atol=1e-6)

    def test_phase_is_invisible_until_interference(self):
        for s in self.each(1):
            s.apply(H, 0).apply(Z, 0)
            np.testing.assert_allclose(s.probabilities(), [0.5, 0.5], atol=1e-6)
            s.apply(H, 0)
            np.testing.assert_allclose(s.probabilities(), [0, 1], atol=1e-6)

    def test_toffoli_truth_table(self):
        for a in range(2):
            for b in range(2):
                for s in self.each(3):
                    if a:
                        s.apply(X, 0)
                    if b:
                        s.apply(X, 1)
                    s.apply(X, 2, controls=[0, 1])
                    want = a | b << 1 | (a & b) << 2
                    np.testing.assert_array_equal(s.probabilities(), np.eye(8)[want])

    def test_named_gates_match_definitions(self):
        np.testing.assert_allclose(S @ S, Z)
        np.testing.assert_allclose(T @ T, S)
        np.testing.assert_allclose(rx(np.pi), -1j * X, atol=1e-12)
        np.testing.assert_allclose(ry(np.pi), -1j * Y, atol=1e-12)
        np.testing.assert_allclose(rz(np.pi), -1j * Z, atol=1e-12)
        np.testing.assert_allclose(phase(np.pi / 2), S, atol=1e-12)

    @needs("gpu")
    def test_measure_bell_pair_agrees_and_collapses(self):
        rng = np.random.default_rng(7)
        seen = set()
        for _ in range(20):
            s = StateVector(2, "gpu").apply(H, 0).apply(X, 1, controls=[0])
            first = s.measure(0, rng)
            self.assertAlmostEqual(s.probability_one(1), first, places=6)
            self.assertEqual(s.measure(1, rng), first)
            np.testing.assert_allclose(np.sum(s.probabilities()), 1, atol=1e-6)
            seen.add(first)
            s.close()
        self.assertEqual(seen, {0, 1})

    def test_certain_outcomes(self):
        rng = np.random.default_rng(0)
        for s in self.each(2):
            self.assertEqual(s.measure(0, rng), 0)
            s.apply(X, 1)
            self.assertEqual(s.measure(1, rng), 1)
            np.testing.assert_array_equal(s.probabilities(), [0, 0, 1, 0])

    def test_sample_ghz_is_reproducible_and_only_all_equal(self):
        for s in self.each(5):
            s.apply(H, 0)
            for q in range(1, 5):
                s.apply(X, q, controls=[0])
            a = s.sample(2000, np.random.default_rng(1))
            self.assertEqual(set(a.tolist()), {0, 31})
            self.assertTrue(800 < np.count_nonzero(a == 31) < 1200)
            np.testing.assert_array_equal(a, s.sample(2000, np.random.default_rng(1)))
            self.assertEqual(s.sample(0, np.random.default_rng(1)).size, 0)


class Sampling(unittest.TestCase):
    def test_basis_state_always_gives_itself(self):
        for backend in ("numpy",) + CARDS:
            with StateVector(10, backend) as s:
                s.apply(X, 0).apply(X, 9)  # chi so 513: chi mot nhom co xac suat, cac nhom khac bang 0
                np.testing.assert_array_equal(s.sample(300, np.random.default_rng(2)), np.full(300, 513))

    @needs("gpu")
    def test_frequencies_follow_probabilities(self):
        rng = np.random.default_rng(8)
        v = rng.standard_normal(1 << 11) + 1j * rng.standard_normal(1 << 11)
        v[rng.random(v.size) < 0.5] = 0  # nhieu phan tu xac suat 0: khong bao gio duoc chon
        v /= np.linalg.norm(v)
        with StateVector(11, "gpu") as s:
            s.set_amplitudes(v)
            p = s.probabilities().astype(np.float64)
            shots = 400_000
            counts = np.bincount(s.sample(shots, rng), minlength=v.size)
        self.assertEqual(counts[p == 0].sum(), 0)
        expected = shots * p / p.sum()
        chi2 = np.sum((counts[p > 0] - expected[p > 0]) ** 2 / expected[p > 0])
        dof = np.count_nonzero(p) - 1
        self.assertLess(abs(chi2 - dof), 5 * np.sqrt(2 * dof))  # lech tren 5 do lech chuan: sai phan bo


class SameBitsEverywhere(unittest.TestCase):
    """Moi backend phai trung tung bit voi ban NumPy doc lap."""

    def run_all(self, qubits, steps, backends, seed=11):
        out = {}
        for backend in backends:
            with StateVector(qubits, backend) as s:
                for m, target, controls in steps:
                    s.apply(m, target, controls)
                record = [bits(s.amplitudes()), bits(s.probabilities()),
                          [s.probability_one(q) for q in range(qubits)]]
                rng = np.random.default_rng(seed)
                record.append(s.sample(500, rng))
                record.append([s.measure(q, rng) for q in range(0, qubits, 2)])
                record.append(bits(s.amplitudes()))
                out[backend] = record
        want = out.pop("numpy")
        for backend, got in out.items():
            with self.subTest(backend=backend):
                for a, b in zip(want, got):
                    np.testing.assert_array_equal(a, b)

    def test_random_circuits(self):
        for seed in range(3):
            self.run_all(6, random_circuit(6, 40, seed), FAST)

    def test_python_reference_interpreter(self):
        self.run_all(3, random_circuit(3, 6, 99), ("numpy", "python"))

    def test_multi_group_sums_on_gpu(self):
        # 2^12 phan tu: nhieu luong cong don, moi luong GROUP phan tu xen ke.
        self.run_all(12, random_circuit(12, 30, 5), ("numpy",) + CARDS)

    def test_loaded_state(self):
        rng = np.random.default_rng(4)
        v = rng.standard_normal(16) + 1j * rng.standard_normal(16)
        v /= np.linalg.norm(v)
        got = {}
        for backend in FAST:
            with StateVector(4, backend) as s:
                s.set_amplitudes(v)
                s.apply(H, 2, controls=[0])
                got[backend] = bits(s.amplitudes())
        for backend in FAST[1:]:
            np.testing.assert_array_equal(got["numpy"], got[backend])


class BadInput(unittest.TestCase):
    def setUp(self):
        self.s = StateVector(3, "numpy")

    def test_size_and_backend(self):
        for q in (0, quantum.MAX_QUBITS + 1, True, 2.0, "3"):
            with self.assertRaises(ValueError):
                StateVector(q, "numpy")
        with self.assertRaises(ValueError):
            StateVector(2, "quantum-hardware")

    def test_gates(self):
        for m in (np.eye(3), [[1, 0], [0, 2]], [[np.nan, 0], [0, 1]], [[1, 1], [0, 1]]):
            with self.assertRaises(ValueError):
                self.s.apply(m, 0)
        for target, controls in ((3, ()), (-1, ()), (True, ()), (0, [0]), (0, [1, 1]), (0, [5])):
            with self.assertRaises(ValueError):
                self.s.apply(X, target, controls)
        np.testing.assert_array_equal(self.s.probabilities(), np.eye(8)[0])  # khong bi sua do dau

    def test_amplitudes(self):
        for v in (np.ones(4), np.ones(8), np.full(8, np.nan)):
            with self.assertRaises(ValueError):
                self.s.set_amplitudes(v)

    def test_measure_and_sample(self):
        with self.assertRaises(ValueError):
            self.s.measure(0, 42)
        with self.assertRaises(ValueError):
            self.s.measure(3, np.random.default_rng())
        for shots in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                self.s.sample(shots, np.random.default_rng())
        with self.assertRaises(ValueError):
            self.s.sample(1, None)


if __name__ == "__main__":
    unittest.main()
