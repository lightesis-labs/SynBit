"""Metadata is in pyproject.toml. This adds the build step: compile the Rust core and ship the
library and the kernel language guide inside the package, so installing a wheel needs no Rust."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
LIBRARY = {"win32": "synbit_core.dll", "darwin": "libsynbit_core.dylib"}.get(sys.platform, "libsynbit_core.so")


class BuildWithCore(build_py):
    def run(self):
        super().run()
        subprocess.run([sys.executable, "-m", "synbit.rust_core", "build"], cwd=ROOT, check=True)
        if self.editable_mode:   # the source tree loads rust/target/release itself
            return
        # cargo resolves a relative CARGO_TARGET_DIR against the folder it runs in
        target = ROOT / "rust" / os.environ.get("CARGO_TARGET_DIR", "target")
        package = Path(self.build_lib) / "synbit"
        shutil.copy2(target / "release" / LIBRARY, package / LIBRARY)
        shutil.copy2(ROOT / "docs" / "AGENT_SPEC.md", package / "AGENT_SPEC.md")


class PlatformWheel(bdist_wheel):
    def get_tag(self):
        """One wheel per operating system, for any Python 3: the core is loaded with ctypes."""
        return "py3", "none", super().get_tag()[2]


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(distclass=NativeDistribution, cmdclass={"build_py": BuildWithCore, "bdist_wheel": PlatformWheel})
