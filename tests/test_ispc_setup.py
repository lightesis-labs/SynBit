"""Getting ISPC (synbit/ispc_setup.py): only the checked release is installed. No network."""
import hashlib
import io
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile

from synbit import ispc_cpu, ispc_setup

WANTED = {"bin/" + ispc_setup.EXECUTABLE: b"compiler", "LICENSE.txt": b"BSD"}
UNWANTED = {"bin/ispc.dll": b"library", "lib/libispc.so.1": b"library", "include/ispcrt.h": b"header"}


def release(name):
    """The bytes of a small archive laid out like an ISPC release."""
    buffer = io.BytesIO()
    files = {f"ispc-v0/{path}": data for path, data in {**WANTED, **UNWANTED}.items()}
    if name.endswith(".zip"):
        with zipfile.ZipFile(buffer, "w") as archive:
            for path, data in files.items():
                archive.writestr(path, data)
    else:
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            for path, data in files.items():
                entry = tarfile.TarInfo(path)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
    return buffer.getvalue()


class IspcSetupTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "ispc"

    def download(self, name, data, digest=None):
        """install() as if this machine's release were `data` under `name`."""
        key = (os.name, ispc_setup.machine())
        archive = (name, digest or hashlib.sha256(data).hexdigest())
        with mock.patch.dict(ispc_setup.ARCHIVES, {key: archive}), \
                mock.patch.object(ispc_setup.urllib.request, "urlopen", return_value=io.BytesIO(data)):
            return ispc_setup.install(self.directory)

    def installed(self):
        return {p.relative_to(self.directory).as_posix(): p.read_bytes()
                for p in self.directory.rglob("*") if p.is_file()}

    def test_unpacks_only_the_compiler_and_its_license(self):
        for name in ("ispc.zip", "ispc.tar.gz"):
            with self.subTest(name):
                self.directory = self.directory.with_name(name.replace(".", "_"))
                path = self.download(name, release(name))
                self.assertEqual(Path(path), self.directory / "bin" / ispc_setup.EXECUTABLE)
                self.assertEqual(self.installed(), WANTED)

    def test_wrong_checksum_installs_nothing(self):
        with self.assertRaisesRegex(OSError, "SHA-256"):
            self.download("ispc.zip", release("ispc.zip"), digest="0" * 64)
        self.assertFalse(self.directory.exists())

    def test_every_download_has_a_checksum(self):
        for name, digest in ispc_setup.ARCHIVES.values():
            self.assertIn(ispc_setup.VERSION, name)
            self.assertRegex(digest, "^[0-9a-f]{64}$")

    def test_a_named_compiler_or_the_off_switch_stops_the_download(self):
        for settings in ({"SYNBIT_ISPC": "somewhere"}, {"SYNBIT_ISPC_DOWNLOAD": "0"}):
            with mock.patch.dict(os.environ, settings):
                self.assertFalse(ispc_setup.automatic())

    def test_downloads_once_when_only_ispc_is_missing(self):
        found = (None, None, ispc_cpu.NO_ISPC)
        with mock.patch.dict(os.environ, {"SYNBIT_ISPC": "", "SYNBIT_ISPC_DOWNLOAD": ""}), \
                mock.patch.dict(ispc_cpu._tools, clear=True), \
                mock.patch.object(ispc_cpu, "_fetched", set()), \
                mock.patch.object(ispc_cpu, "_look_up", return_value=found), \
                mock.patch.object(ispc_setup, "install", side_effect=OSError("offline")) as install:
            ispc_cpu.status()
            install.assert_not_called()  # asking is not using
            with warnings.catch_warnings(record=True) as caught, self.assertLogs("synbit.ispc_cpu"):
                warnings.simplefilter("always")
                ispc_cpu._setup(fetch=True)
            ispc_cpu._setup(fetch=True)
            install.assert_called_once_with()
            self.assertIn("offline", str(caught[0].message))


if __name__ == "__main__":
    unittest.main()
