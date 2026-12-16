"""The load generator against a server that wants a key, and the kit for a second machine.
Needs `cargo build --release` in server/."""
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]
import net_bench  # noqa: E402

BUILT = os.path.exists(net_bench.SERVER) and os.path.exists(net_bench.LOAD)


@unittest.skipUnless(BUILT, "synbit-server and load are not built")
class LoadClientTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.paths = net_bench.write_inputs(self.folder, "lookup", count=256)
        patch = mock.patch.dict(os.environ, {"SYNBIT_TOKEN": "key of this test"})
        patch.start()
        self.addCleanup(patch.stop)

    def load(self, address):
        return net_bench.load(address, self.paths, connections=4, warmup=0, seconds=1)

    def test_calls_with_the_servers_key_and_is_refused_without_it(self):
        with net_bench.server(net_bench.rust_command(self.paths, "cpu")) as address:
            self.assertGreater(self.load(address)["requests_per_s"], 0)
            for key in ("another key", ""):
                with mock.patch.dict(os.environ, {"SYNBIT_TOKEN": key}):
                    with self.assertRaisesRegex(RuntimeError, "401"):
                        self.load(address)

    @unittest.skipUnless(os.name == "nt", "the kit built here runs on Windows")
    def test_kit_runs_from_its_own_folder(self):
        import net_load

        kit = os.path.join(self.folder, "a kit")
        with net_bench.server(net_bench.rust_command(self.paths, "cpu")) as address:
            net_load.write_kit(kit, address, os.environ["SYNBIT_TOKEN"], self.paths)
            script = os.path.join(kit, "run.cmd")
            with open(script, encoding="ascii") as f:
                short = f.read().replace("--seconds 10", "--seconds 1").replace("pause\n", "")
            with open(script, "w", encoding="ascii", newline="\r\n") as f:
                f.write(short)
            # no key in the caller's environment: the script brings its own
            environment = {k: v for k, v in os.environ.items() if k != "SYNBIT_TOKEN"}
            out = subprocess.run(["cmd", "/c", script], env=environment, capture_output=True,
                                 text=True, timeout=120, cwd=ROOT)
        self.assertEqual(out.stdout.count("requests_per_s"), len(net_load.CONNECTIONS), out.stdout + out.stderr)


if __name__ == "__main__":
    unittest.main()
