"""The one step install: source archive -> wheel -> a package that runs without the source tree.

Needs Cargo and setuptools 77+. It compiles the Rust core from scratch, so it takes a while."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile

from synbit import toolkit

ROOT = Path(__file__).resolve().parent.parent
try:
    import setuptools
    CAN_BUILD = int(setuptools.__version__.split(".")[0]) >= 77
except ImportError:
    CAN_BUILD = False


def run(words, cwd, env=None):
    done = subprocess.run([sys.executable, *words], cwd=cwd, env=env, capture_output=True,
                          encoding="utf-8", errors="replace")
    if done.returncode:
        raise AssertionError(f"{words} failed\n{done.stdout}\n{done.stderr}")
    return done.stdout


@unittest.skipUnless(CAN_BUILD, "needs setuptools 77 or newer")
class Wheel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        temp = Path(folder.name)
        dist, source, cls.site, cls.work = (temp / name for name in ("dist", "source", "site", "work"))
        cls.work.mkdir()
        # egg_info goes to the temporary folder, so an old file list in the source tree cannot
        # hide a file that MANIFEST.in forgets
        run(["setup.py", "-q", "egg_info", "--egg-base", str(temp), "sdist", "-d", str(dist)], ROOT)
        with tarfile.open(next(dist.glob("*.tar.gz"))) as archive:
            archive.extractall(source, filter="data")
        env = {**os.environ, "CARGO_TARGET_DIR": str(temp / "target")}
        run(["setup.py", "-q", "bdist_wheel", "-d", str(dist)], next(source.iterdir()), env)
        cls.wheel = next(dist.glob("*.whl"))
        with zipfile.ZipFile(cls.wheel) as archive:
            cls.names = set(archive.namelist())
            archive.extractall(cls.site)

    def installed(self, *words):
        env = {**os.environ, "PYTHONPATH": str(self.site)}
        env.pop("SYNBIT_CORE_LIBRARY", None)
        return run(words, self.work, env)

    def test_contents(self):
        modules = {f"synbit/{path.name}" for path in (ROOT / "synbit").glob("*.py")}
        self.assertEqual({name for name in self.names if name.endswith(".py")}, modules)
        self.assertIn("synbit/AGENT_SPEC.md", self.names)
        self.assertTrue(any(name.endswith((".dll", ".so", ".dylib")) for name in self.names), self.names)
        python, abi, platform = self.wheel.stem.split("-")[-3:]
        self.assertEqual((python, abi), ("py3", "none"))
        self.assertNotEqual(platform, "any")

    def test_runs_without_the_source_tree(self):
        where = self.installed("-c", "import synbit; print(synbit.__file__)").strip()
        self.assertTrue(Path(where).resolve().is_relative_to(self.site.resolve()), where)
        (self.work / "squares.py").write_text("def k(t: index) -> i32:\n    return t * t\n", encoding="utf8")
        reply = json.loads(self.installed("-m", "synbit", "run", "squares.py", "-n", "4",
                                          "--backend", "cpu", "--json"))
        self.assertEqual(reply["out"]["head"], [0, 1, 4, 9])
        self.assertEqual(self.installed("-m", "synbit", "guide").strip(), toolkit.language_guide())


if __name__ == "__main__":
    unittest.main()
