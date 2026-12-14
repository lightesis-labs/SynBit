"""The MCP server, driven by the official client. Needs the Rust core and the `mcp` extra."""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from synbit import toolkit
from synbit.agent import Session

ROOT = Path(__file__).resolve().parent.parent
HAS_MCP = importlib.util.find_spec("mcp") is not None
if HAS_MCP:
    from mcp import Client, StdioServerParameters

    from synbit import mcp_server

TWICE = "def k(t: index, a: i32s) -> i32:\n    return a[t] * 2\n"
CLIENT_LIMIT = 2048   # some assistants cut server instructions and tool descriptions here


@unittest.skipUnless(HAS_MCP, "the mcp extra is not installed")
class Server(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.session = Session()
        self.addCleanup(self.session.close)

    def _callTestMethod(self, method):
        """The client must be opened and closed by the task that uses it, so each test method
        runs inside `async with`."""
        async def connected():
            async with Client(mcp_server.build_server(self.session)) as self.client:
                await method()
        super()._callTestMethod(connected)

    async def call(self, name, **arguments):
        result = await self.client.call_tool(name, {"backend": "cpu", **arguments}
                                             if name in ("run", "batch", "pipe", "reduce", "scan") else arguments)
        return result.is_error, result.content[0].text

    async def ok(self, name, **arguments):
        failed, text = await self.call(name, **arguments)
        self.assertFalse(failed, text)
        return json.loads(text)

    async def refused(self, part, name, **arguments):
        failed, text = await self.call(name, **arguments)
        self.assertTrue(failed, text)
        self.assertIn(part, text)

    async def test_tools_and_texts_fit_an_assistant(self):
        tools = {tool.name: tool for tool in (await self.client.list_tools()).tools}
        self.assertEqual(set(tools), {"run", "batch", "pipe", "put", "load", "save", "get", "reduce",
                                      "scan", "free"})
        self.assertEqual(tools["run"].description, toolkit.language_guide())
        self.assertIn("def k(t: index", tools["run"].description)
        for text in [mcp_server.INSTRUCTIONS, *(t.description for t in tools.values())]:
            self.assertLessEqual(len(text), CLIENT_LIMIT)

    async def test_put_run_pipe_reduce_scan_get_free(self):
        h = (await self.ok("put", values=[1, 2, 3]))["h"]
        run = await self.ok("run", src=TWICE, n=3, args=[h])
        self.assertEqual((run["head"], run["backend"]), ([2, 4, 6], "cpu"))
        piped = await self.ok("pipe", bind={"x": h}, steps=[{"src": TWICE, "n": 3, "args": ["$x"], "out": "y"},
                                                            {"src": TWICE, "n": 3, "args": ["$y"]}])
        self.assertEqual(piped["last"]["head"], [4, 8, 12])
        self.assertEqual((await self.ok("reduce", h=run["out"]))["value"], 12)
        scanned = await self.ok("scan", h=h)
        self.assertEqual((await self.ok("get", h=scanned["h"]))["values"], [1, 3, 6])
        both = await self.ok("batch", n=3, args=[h], cands=[{"src": TWICE}, {"src": "def"}])
        self.assertEqual([r["ok"] for r in both["results"]], [True, False])
        self.assertEqual((await self.ok("free", hs=[h]))["freed"], 1)
        await self.refused("unknown handle", "get", h=h)

    async def test_files(self):
        source, target = str(self.folder / "in.npy"), str(self.folder / "out.npy")
        np.save(source, np.arange(5, dtype=np.float64))
        loaded = await self.ok("load", path=source)
        self.assertEqual((loaded["n"], loaded["dtype"]), (5, "f32"))
        await self.ok("save", h=loaded["h"], path=target)
        np.testing.assert_array_equal(np.load(target), np.arange(5, dtype=np.float32))
        await self.refused("exists", "save", h=loaded["h"], path=target)
        await self.refused("unknown handle", "save", h="bnothing", path=str(self.folder / "x.npy"))
        await self.refused("No such file", "load", path=str(self.folder / "absent.npy"))
        await self.refused("cannot use", "load", path=source, dtype="i32")
        grid = str(self.folder / "grid.npy")
        np.save(grid, np.ones((2, 2)))
        await self.refused("one-dimensional", "load", path=grid)

    async def test_values_are_not_silently_truncated(self):
        self.assertEqual((await self.ok("put", values=[1.5, 2]))["dtype"], "f32")
        self.assertEqual((await self.ok("put", values=[]))["n"], 0)
        await self.refused("cannot use", "put", values=[1.5], dtype="i32")
        await self.refused("do not fit", "put", values=[-1], dtype="u32")

    async def test_failures_say_stage_and_place(self):
        await self.refused('"stage":"parse"', "run", src="def k(", n=1)
        h = (await self.ok("put", values=[1, 2]))["h"]
        await self.refused('"thread":1', "run", src="def k(t: index, a: i32s) -> i32:\n    return a[t + 1]\n",
                           n=2, args=[h])
        await self.refused("backend", "run", src=TWICE, n=1, args=[h], backend="tpu")

    async def test_calls_at_the_same_time(self):
        source = "def k(t: index, s: i32) -> i32:\n    return t + s\n"
        replies = await asyncio.gather(*(self.ok("run", src=source, n=4, args=[i]) for i in range(16)))
        self.assertEqual([r["head"][0] for r in replies], list(range(16)))

    async def test_auto_backend_is_named(self):
        result = await self.client.call_tool("run", {"src": "def k(t: index) -> i32:\n    return t\n", "n": 3})
        self.assertFalse(result.is_error, result.content[0].text)
        self.assertIn(json.loads(result.content[0].text)["backend"], toolkit.PREFERRED)


@unittest.skipUnless(HAS_MCP, "the mcp extra is not installed")
class OverStdio(unittest.IsolatedAsyncioTestCase):
    async def test_both_protocol_generations(self):
        server = StdioServerParameters(command=sys.executable, args=["-m", "synbit", "mcp"],
                                       env={**os.environ, "PYTHONPATH": str(ROOT)})
        for mode in ("auto", "legacy"):   # current revision, and the initialize handshake
            with self.subTest(mode=mode):
                async with Client(server, mode=mode) as client:
                    result = await client.call_tool("run", {"src": "def k(t: index) -> i32:\n    return t * t\n",
                                                            "n": 4})
                    self.assertFalse(result.is_error, result.content[0].text)
                    self.assertEqual(json.loads(result.content[0].text)["head"], [0, 1, 4, 9])


if __name__ == "__main__":
    unittest.main()
