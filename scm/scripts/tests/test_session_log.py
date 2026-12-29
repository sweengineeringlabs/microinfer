"""Tests for the session audit log. Run: python3 scm/scripts/tests/test_session_log.py"""
import json
import os
import queue
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inference_engine as engine
from session_log import MASK, SessionLog, redact


def call(name, args):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": name, "arguments": json.dumps(args)}}]}


class SessionLogTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ws = Path(tmp.name).resolve() / "ws"
        self.ws.mkdir()
        self.dir = Path(tmp.name) / "state" / "sessions"

    def log(self, **kw):
        log = SessionLog(self.dir, **kw)
        self.addCleanup(log.close)
        return log

    def records(self):
        files = list(self.dir.glob("*.jsonl"))
        self.assertEqual(len(files), 1)
        return [json.loads(line) for line in files[0].read_text().splitlines()]

    def test_file_is_private_and_only_created_when_used(self):
        log = self.log(model="m")
        self.assertFalse(self.dir.exists())
        log.event("prompt", text="hi")
        self.assertEqual(stat.S_IMODE(log.path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.dir.stat().st_mode), 0o700)
        self.assertEqual([r["event"] for r in self.records()], ["session_start", "prompt"])

    def test_single_agent_turn_is_recorded(self):
        replies = [call("run_shell", {"command": "echo hi; exit 4"}), {"role": "assistant", "content": "failed"}]
        with mock.patch.object(engine, "chat_with_tools", side_effect=replies):
            engine.run_tool_turn("", "", self.ws, [], "go", 10, 5, quiet=True, session_log=self.log())
        _, started, result = self.records()
        self.assertEqual(started["args"], {"command": "echo hi; exit 4"})
        self.assertEqual((result["status"], result["exit_code"]), ("failed", 4))

    def test_call_is_logged_before_it_runs(self):
        log = self.log()
        with mock.patch.object(engine, "chat_with_tools", return_value=call("run_shell", {"command": "x"})), \
                mock.patch.object(engine, "run_tool", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                engine.run_tool_turn("", "", self.ws, [], "go", 10, 5, quiet=True, session_log=log)
        self.assertEqual(self.records()[-1]["event"], "tool_call")

    def test_team_agent_is_recorded_including_denied_calls(self):
        agent = {"name": "Architect", "url": "", "model": "", "workdir": str(self.ws), "tool_policy": "read_only", "session_log": self.log()}
        replies = [call("run_shell", {"command": "x"}), {"role": "assistant", "content": "ok"}]
        with mock.patch.object(engine, "chat_with_tools", side_effect=replies):
            engine._agent_worker(agent, [{"role": "user", "content": "go"}], 10, 5, queue.Queue(), "A")
        recs = self.records()[1:]
        self.assertEqual([r["event"] for r in recs], ["prompt", "tool_call", "tool_result", "reply"])
        self.assertTrue(all(r["agent"] == "Architect" for r in recs))
        self.assertEqual(recs[2]["status"], "error")

    def test_secrets_are_masked(self):
        secrets = [
            ("export API_KEY=abc123xyz", "abc123xyz"), ('{"password": "hunter2 x"}', "hunter2 x"),
            ("Authorization: Bearer abc.def.ghi", "abc.def.ghi"), ("https://bob:s3cret@host/x", "s3cret"),
            ("key sk-" + "a" * 24, "a" * 24), ("ghp_" + "b" * 36, "b" * 36), ("AKIA" + "C" * 16, "C" * 16),
            ("-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----", "MIIabc"),
        ]
        for text, secret in secrets:
            with self.subTest(text[:20]):
                self.assertNotIn(secret, redact(text))
        self.assertEqual(redact("max_tokens = 4096"), "max_tokens = 4096")
        with mock.patch.dict(os.environ, {"MY_TOKEN": "plainvalue99"}):
            self.assertEqual(redact("got plainvalue99"), f"got {MASK}")
        self.log().event("tool_call", args={"token": "zzz", "path": "a"})
        self.assertEqual(self.records()[-1]["args"], {"token": MASK, "path": "a"})

    def test_masking_is_fast_on_large_unbroken_text(self):
        start = time.monotonic()
        for text in ("x" * 1_000_000, "token" * 200_000, "://a:" * 200_000, "eyJ-" * 250_000, " " * 1_000_000):
            redact(text)
        self.assertLess(time.monotonic() - start, 10)

    def test_prune_removes_only_old_session_logs(self):
        self.dir.mkdir(parents=True)
        old, recent, other = ("20200101T000000Z-0123abcd.jsonl", "20200101T000000Z-0123abce.jsonl", "keep.jsonl")
        for name in (old, recent, other):
            (self.dir / name).write_text("{}\n")
        past = time.time() - 31 * 86400
        for name in (old, other):
            os.utime(self.dir / name, (past, past))
        self.log(retention_days=30).event("prompt", text="x")
        self.assertFalse((self.dir / old).exists())
        self.assertTrue((self.dir / recent).exists() and (self.dir / other).exists())

    def test_logging_failure_does_not_stop_the_agent(self):
        self.dir.parent.mkdir()
        self.dir.write_text("not a directory")
        log = self.log()
        with mock.patch("sys.stderr") as err:
            log.event("prompt", text="x")
            log.event("prompt", text="y")
        self.assertIn("logging stopped", "".join(c.args[0] for c in err.write.call_args_list))

    def test_concurrent_writes_stay_whole(self):
        log = self.log()
        threads = [threading.Thread(target=lambda: [log.event("e", text="x" * 5000) for _ in range(50)]) for _ in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual([r["seq"] for r in self.records()], list(range(1, 202)))


if __name__ == "__main__":
    unittest.main()
