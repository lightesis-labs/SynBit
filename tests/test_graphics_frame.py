"""A frame of several passes must come out the same everywhere, pass by pass."""
import unittest

import numpy as np

from bench import graphics_frame as frame
from machine import BACKENDS
from synbit import cpu_ref, rust_core
from synbit.cuda import CudaError, Gpu

WIDTH, HEIGHT = 32, 18  # small: the Python reference runs every pixel one by one
EMPTY = np.zeros(0, np.uint32)
GRID = (8, 8, 8)  # few cells, for the same reason, but enough for lists shorter than the scene


class GraphicsFrame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.programs = frame.compile_passes()
        cls.reference = frame.render(cls.programs, WIDTH, HEIGHT, cpu_ref.run, grid=GRID)

    def render(self, backend, scene=frame.SCENE, grid=GRID):
        if backend == "python":
            run = cpu_ref.run
        else:
            def run(*args):
                return rust_core.run(*args, backend=backend)
        return frame.render(self.programs, WIDTH, HEIGHT, run, scene, grid)

    def test_cell_lists_change_no_bit_of_the_picture(self):
        piled = np.concatenate([frame.SCENE[:4]] * (frame.NEAR_CAP + 1))  # too many for one list
        for name, scene in (("few", frame.SCENE), ("crowd", frame.crowd(48)), ("piled", piled)):
            with self.subTest(name):
                listed = self.render("cpu", scene, frame.GRID)
                every = self.render("cpu", scene, (0, 0, 0))
                for number in range(1, frame.IMAGE + 1):
                    np.testing.assert_array_equal(listed[number], every[number], err_msg=f"buffer {number}")
                counts = listed[frame.COUNTS].view(np.int32)
                if name == "piled":
                    self.assertTrue((counts == -1).any())
                else:
                    self.assertTrue(((counts >= 0) & (counts < len(scene) // 4)).any())

    def compare(self, scene, want):
        for backend in ("cpu", "gpu", "vulkan"):
            try:
                got = self.render(backend, scene)
            except rust_core.RustError as error:
                if backend == "cpu":
                    raise
                print(f"{backend} skipped: {error}")
                continue
            for number, (a, b) in enumerate(zip(want, got)):
                np.testing.assert_array_equal(a, b, err_msg=f"{backend}, buffer {number}")

    def test_every_pass_matches_the_python_reference(self):
        buffers = self.reference
        self.compare(frame.SCENE, buffers)
        depth = buffers[frame.DEPTH].view(np.float32)
        sun = buffers[frame.SUN].view(np.float32)
        # the picture really has sky, surfaces, lit points and shadowed points
        self.assertTrue((depth < 0).any() and (depth > 0).any())
        self.assertTrue((sun[depth > 0] == 0).any() and (sun[depth > 0] == 1).any())

    def test_scene_without_objects_leaves_only_the_floor(self):
        buffers = self.render("python", EMPTY)
        self.compare(EMPTY, buffers)
        depth = buffers[frame.DEPTH].view(np.float32)
        height = buffers[frame.SURFACE].view(np.float32)[1::6][depth > 0]
        self.assertTrue(height.size)
        np.testing.assert_allclose(height, -1.0, atol=0.01)

    def test_cut_off_scene_data_is_reported(self):
        for backend in ("python",) + BACKENDS:
            with self.subTest(backend), self.assertRaisesRegex(
                    (cpu_ref.Fault, rust_core.RustError), "out of bounds"):
                self.render(backend, frame.SCENE[:-1])

    def test_passes_side_by_side_give_the_same_picture(self):
        try:
            gpu = Gpu()
        except (OSError, CudaError) as error:
            self.skipTest(f"no CUDA: {error}")
        want = self.reference
        resident = frame.CudaFrame(gpu, self.programs, WIDTH, HEIGHT, grid=GRID)
        queues = [gpu.stream() for _ in frame.INDEPENDENT]
        try:
            resident.prepare()
            for number in range(1, frame.BUFFERS):
                resident.buffers[number].zero()
            resident.draw(queues)
            resident.check()
            for number, expected in enumerate(want):
                np.testing.assert_array_equal(resident.read(number), expected, err_msg=f"buffer {number}")
        finally:
            for queue in queues:
                gpu.free_stream(queue)
            resident.free()


if __name__ == "__main__":
    unittest.main()
