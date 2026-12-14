"""The Linux image (Dockerfile). Set SYNBIT_DOCKER_IMAGE to a built image to run these:

    docker build -t synbit:local .
    SYNBIT_DOCKER_IMAGE=synbit:local python -m unittest tests.test_docker
"""
import json
import os
import subprocess
import time
import unittest
import urllib.error
import urllib.request

IMAGE = os.environ.get("SYNBIT_DOCKER_IMAGE")


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=120)


@unittest.skipUnless(IMAGE, "SYNBIT_DOCKER_IMAGE is not set")
class DockerImageTest(unittest.TestCase):
    def test_cpu_server_answers_the_example_without_a_card(self):
        self.serves_the_example("cpu")

    def test_vulkan_server_answers_the_example_without_a_card(self):
        # Mesa's software adapter stands in for an AMD or Intel card.
        self.serves_the_example("vulkan")

    def serves_the_example(self, backend):
        started = docker("run", "-d", "-e", "SYNBIT_TOKEN=t", "-e", f"SYNBIT_BACKEND={backend}",
                         "-p", "127.0.0.1::8080", IMAGE)
        self.assertEqual(started.returncode, 0, started.stderr)
        container = started.stdout.strip()
        self.addCleanup(docker, "rm", "-f", container)
        url = "http://" + docker("port", container, "8080").stdout.splitlines()[0]
        health = urllib.request.Request(url + "/healthz", headers={"Authorization": "Bearer t"})
        deadline = time.monotonic() + 20
        while True:
            try:
                urllib.request.urlopen(health, timeout=2).close()
                break
            except (urllib.error.URLError, ConnectionError):
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.1)

        def batch(headers):
            request = urllib.request.Request(url + "/batch", b"[0,3,1023,1025]",
                                             {"Content-Type": "application/json", **headers})
            with urllib.request.urlopen(request, timeout=10) as response:
                return json.load(response)

        self.assertEqual(batch({"Authorization": "Bearer t"}), [0, 9, 1023 * 1023, 1])
        with self.assertRaises(urllib.error.HTTPError) as refused:
            batch({})
        self.assertEqual(refused.exception.code, 401)
        refused.exception.close()
        self.assertEqual(docker("stop", container).returncode, 0)
        self.assertEqual(docker("inspect", "-f", "{{.State.ExitCode}}", container).stdout.strip(), "0")

    def test_start_refuses_a_missing_card_or_token(self):
        result = docker("run", "--rm", "-e", "SYNBIT_TOKEN=t", IMAGE)
        self.assertEqual(result.returncode, 1)
        self.assertIn("--gpus all", result.stderr)
        for token in ([], ["-e", "SYNBIT_TOKEN="]):
            result = docker("run", "--rm", "-e", "SYNBIT_BACKEND=cpu", *token, IMAGE)
            self.assertEqual(result.returncode, 1)
            self.assertIn("requires SYNBIT_TOKEN", result.stderr)

    def test_commands_run_as_an_unprivileged_user(self):
        doctor = docker("run", "--rm", IMAGE, "synbit", "doctor")
        self.assertEqual(doctor.returncode, 0, doctor.stderr)
        self.assertIn("cpu: ok", doctor.stdout)
        self.assertNotEqual(docker("run", "--rm", IMAGE, "id", "-u").stdout.strip(), "0")
        compiled = docker("run", "--rm", IMAGE, "synbit-compile",
                          "/opt/synbit/example/kernel.py", "/tmp/program.json")
        self.assertEqual(compiled.returncode, 0, compiled.stderr)
        bad = docker("run", "--rm", IMAGE, "synbit-compile", "/missing.py", "/tmp/program.json")
        self.assertEqual(bad.returncode, 1)
        self.assertIn("synbit-compile:", bad.stderr)


if __name__ == "__main__":
    unittest.main()
