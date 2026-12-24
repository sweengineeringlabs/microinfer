"""Regression tests for the agent tools in inference_engine.py. No model or network needed.

Run: python3 scm/scripts/tests/test_agent_tools.py
"""
import json
import queue
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inference_engine as engine


def tool_call(name, arguments):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}}],
    }


class ToolTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ws = Path(tmp.name).resolve()

    def tool(self, name, policy="full", **args):
        return engine.run_tool(self.ws, name, args, policy=policy)

    def init_repo(self):
        (self.ws / "a.txt").write_text("one\n")
        for cmd in (
            ["init", "-q"],
            ["add", "-A"],
            ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "init"],
        ):
            subprocess.run(["git", *cmd], cwd=self.ws, check=True, capture_output=True)


class ShellTests(ToolTestCase):
    def test_failure_with_output_reports_exit_code(self):
        out = self.tool("run_shell", command="echo building; exit 3")
        self.assertTrue(out.startswith("(exit 3)"), out)
        self.assertIn("building", out)

    def test_success_output_is_unchanged(self):
        self.assertEqual(self.tool("run_shell", command="echo ok"), "ok")
        self.assertEqual(self.tool("run_shell", command="true"), "(exit 0)")

    def test_git_failure_reports_exit_code(self):
        self.init_repo()
        self.assertTrue(self.tool("git", args="show no-such-ref").startswith("(exit 128)"))

    def test_long_output_keeps_both_ends(self):
        out = self.tool("run_shell", command="seq 1 200000; exit 1")
        self.assertLess(len(out), 9000)
        self.assertTrue(out.startswith("(exit 1) COMMAND FAILED\n1\n"))
        self.assertTrue(out.endswith("200000"))
        self.assertIn("characters omitted", out)


    def test_timeout_stops_children_and_keeps_output(self):
        start = time.monotonic()
        with mock.patch.object(engine, "_DEFAULT_SHELL_TIMEOUT", 1):
            out = self.tool("run_shell", command="echo started; (sleep 3; touch late) & sleep 30")
        self.assertLess(time.monotonic() - start, 3)
        self.assertTrue(out.startswith("(stopped: exceeded the 1s"), out)
        self.assertIn("started", out)
        time.sleep(2.5)
        self.assertFalse((self.ws / "late").exists())

    def test_background_child_does_not_block(self):
        start = time.monotonic()
        self.assertEqual(self.tool("run_shell", command="sleep 4 & echo up"), "up")
        self.assertLess(time.monotonic() - start, 2)

    def test_runaway_output_is_stopped(self):
        with mock.patch.object(engine, "_MAX_SHELL_CAPTURE", 1_000_000):
            out = self.tool("run_shell", command="yes")
        self.assertTrue(out.startswith("(stopped: produced more than"), out[:80])
        self.assertLess(len(out), 9000)


class LoopGuardTests(ToolTestCase):
    def run_turn(self, replies):
        messages = []
        with mock.patch.object(engine, "chat_with_tools", side_effect=replies) as chat:
            text, _ = engine.run_tool_turn("", "", self.ws, messages, "hi", 10, 5, quiet=True)
        return text, messages, chat

    def test_repeating_turn_is_warned_then_stopped(self):
        def reply(*_a, no_tools=False, **_k):
            if no_tools:
                return {"role": "assistant", "content": "unresolved"}
            return tool_call("run_shell", '{"command": "echo same"}')

        text, messages, chat = self.run_turn(reply)
        self.assertEqual(text, "unresolved")
        self.assertEqual(chat.call_count, 8)  # 1 new call + 6 repeats + final answer
        self.assertTrue(any("[note: the last 3 tool calls" in (m.get("content") or "") for m in messages))

    def test_edit_and_retest_cycle_is_not_a_loop(self):
        replies = []
        for i in range(10):
            replies.append(tool_call("write_file", json.dumps({"path": "a.py", "content": str(i)})))
            replies.append(tool_call("run_shell", '{"command": "echo still failing; exit 1"}'))
        replies.append({"role": "assistant", "content": "done"})
        text, messages, _ = self.run_turn(replies)
        self.assertEqual(text, "done")
        self.assertFalse(any("[note:" in (m.get("content") or "") for m in messages))


class ApprovalTests(ToolTestCase):
    DESTRUCTIVE = (
        "rm notes.txt", "cd x && rm -rf y", "sudo rm a", "/bin/rm a", "ls; rmdir d", "find . -name '*.tmp' -delete",
        "find . -exec rm {} +", "ls | xargs rm", "ls | xargs -0 rm -f", "bash -c 'rm a'", "echo $(rm a)", "FOO=1 rm a",
        "if true; then rm a; fi", "truncate -s 0 a", "python3 -c 'import os; os.remove(\"a\")'",
        "git clean -fd", "git reset --hard", "git push --force", "git push -f origin x", "git checkout -- a",
        "git -C sub reset --hard", "git push origin :gone", "git stash drop",
    )
    SAFE = (
        "ls -la", "sh build.sh", "cargo build", "grep -rn rm .", "echo rm", "cat rm.txt", "mv a b", "git status",
        "git clean -n", "git reset HEAD a", "git push", "git checkout -b new", "npm run format", "find . -name rm",
        "git restore --staged a", "docker ps",
    )

    def test_destructive_commands_are_recognised(self):
        for cmd in self.DESTRUCTIVE:
            with self.subTest(cmd):
                self.assertTrue(engine._needs_approval("run_shell", {"command": cmd}))
        self.assertTrue(engine._needs_approval("git", {"args": "reset --hard HEAD~1"}))

    def test_ordinary_commands_are_not_blocked(self):
        for cmd in self.SAFE:
            with self.subTest(cmd):
                self.assertFalse(engine._needs_approval("run_shell", {"command": cmd}))

    def delete_with(self, approve):
        f = self.ws / "keep.txt"
        f.write_text("x")
        messages = []
        replies = [tool_call("run_shell", '{"command": "rm keep.txt"}'), {"role": "assistant", "content": "ok"}]
        with mock.patch.object(engine, "chat_with_tools", side_effect=replies):
            engine.run_tool_turn("", "", self.ws, messages, "hi", 10, 5, quiet=True, approve=approve)
        return f.exists(), messages[2]["content"]

    def test_delete_is_refused_unless_approved(self):
        for approve in (None, lambda *_: False):
            exists, out = self.delete_with(approve)
            self.assertTrue(exists)
            self.assertIn("not approved", out)
        self.assertFalse(self.delete_with(lambda *_: True)[0])

    def test_prompt_needs_an_explicit_yes(self):
        for answer, want in (("y", True), ("yes", True), ("", False), ("n", False), ("ok", False)):
            with mock.patch("builtins.input", return_value=answer), mock.patch("builtins.print"):
                self.assertEqual(engine._ask_approval("run_shell", {"command": "rm a"}), want)
        with mock.patch("builtins.input", side_effect=EOFError), mock.patch("builtins.print"):
            self.assertFalse(engine._ask_approval("run_shell", {"command": "rm a"}))

    def test_team_agent_cannot_delete(self):
        (self.ws / "keep.txt").write_text("x")
        agent = {"url": "", "model": "", "workdir": str(self.ws), "tool_policy": "full"}
        replies = [tool_call("run_shell", '{"command": "rm keep.txt"}'), {"role": "assistant", "content": "ok"}]
        with mock.patch.object(engine, "chat_with_tools", side_effect=replies):
            engine._agent_worker(agent, [{"role": "user", "content": "hi"}], 10, 5, queue.Queue(), "A")
        self.assertTrue((self.ws / "keep.txt").exists())

    def test_turn_time_limit_ends_with_a_report(self):
        def reply(*_a, no_tools=False, **_k):
            if no_tools:
                return {"role": "assistant", "content": "unresolved"}
            time.sleep(0.06)
            return tool_call("run_shell", '{"command": "date +%N"}')

        with mock.patch.object(engine, "chat_with_tools", side_effect=reply), \
                mock.patch.object(engine, "_DEFAULT_TURN_TIMEOUT", 0.2):
            text, elapsed = engine.run_tool_turn("", "", self.ws, [], "hi", 10, 5, quiet=True)
        self.assertEqual(text, "unresolved")
        self.assertLess(elapsed, 3)


class FailureClaimTests(ToolTestCase):
    FAILING = tool_call("run_shell", '{"command": "echo all steps finished; exit 7"}')
    WRONG = {"role": "assistant", "content": "Build succeeded with exit code 7."}
    RIGHT = {"role": "assistant", "content": "The build failed with exit code 7."}

    def turn(self, *replies):
        messages = []
        with mock.patch.object(engine, "chat_with_tools", side_effect=list(replies)) as chat:
            text, _ = engine.run_tool_turn("", "", self.ws, messages, "build it", 10, 5, quiet=True)
        return text, chat.call_count, messages

    def test_false_success_is_sent_back(self):
        text, calls, messages = self.turn(self.FAILING, self.WRONG, self.RIGHT)
        self.assertEqual((text, calls), (self.RIGHT["content"], 3))
        self.assertIn("exited with code 7", messages[-2]["content"])

    def test_correction_happens_only_once(self):
        text, calls, _ = self.turn(self.FAILING, self.WRONG, self.WRONG)
        self.assertEqual((text, calls), (self.WRONG["content"], 3))

    def test_honest_answers_are_left_alone(self):
        for answer in ("The build failed with exit code 7.", "It did not succeed (exit 7).", "The tests didn't pass.",
                       "Build unsuccessful, exit code 7.", "Exit code 7."):
            with self.subTest(answer):
                self.assertEqual(self.turn(self.FAILING, {"role": "assistant", "content": answer})[1], 2)

    def test_success_after_a_retry_is_left_alone(self):
        ok = tool_call("run_shell", '{"command": "true"}')
        self.assertEqual(self.turn(self.FAILING, ok, {"role": "assistant", "content": "Build succeeded."})[1], 3)

    def test_team_agent_is_corrected(self):
        events = queue.Queue()
        agent = {"url": "", "model": "", "workdir": str(self.ws), "tool_policy": "full"}
        with mock.patch.object(engine, "chat_with_tools", side_effect=[self.FAILING, self.WRONG, self.RIGHT]):
            engine._agent_worker(agent, [{"role": "user", "content": "hi"}], 10, 5, events, "a")
        last = list(events.queue)[-1]
        self.assertEqual((last[0], last[2]), ("done", self.RIGHT["content"]))


class FileTests(ToolTestCase):
    def read_all(self, cache):
        parts, offset = [], 0
        for _ in range(50):
            out, _ = cache.execute(self.ws, "read_file", {"path": "big.txt", "offset": offset})
            body, sep, note = out.rpartition("\n[truncated: ")
            if not sep:
                return "".join(parts) + out
            parts.append(body)
            offset = int(note.split("offset=")[1].split()[0])
        self.fail("read_file never reached the end")

    def test_long_file_can_be_read_completely(self):
        for text in ("".join(f"line {i}\n" for i in range(3000)), "x" * 20000):
            (self.ws / "big.txt").write_text(text)
            self.assertEqual(self.read_all(engine.ToolCache()), text)

    def test_short_file_has_no_marker(self):
        (self.ws / "s.txt").write_text("hi\n")
        self.assertEqual(self.tool("read_file", path="s.txt"), "hi\n")

    def test_offset_past_end_is_an_error(self):
        (self.ws / "s.txt").write_text("hi\n")
        with self.assertRaises(ValueError):
            self.tool("read_file", path="s.txt", offset=99)

    def test_ambiguous_edit_is_rejected_and_file_untouched(self):
        f = self.ws / "e.txt"
        f.write_text("x=1\nx=1\n")
        with self.assertRaisesRegex(ValueError, "2 places"):
            self.tool("edit_file", path="e.txt", old="x=1", new="x=2")
        self.assertEqual(f.read_text(), "x=1\nx=1\n")

    def test_unique_edit_still_works(self):
        f = self.ws / "e.txt"
        f.write_text("x=1\ny=1\n")
        self.tool("edit_file", path="e.txt", old="x=1", new="x=2")
        self.assertEqual(f.read_text(), "x=2\ny=1\n")

    def test_path_outside_workspace_is_rejected(self):
        with self.assertRaises(ValueError):
            self.tool("read_file", path="../outside.txt")


class GitTests(ToolTestCase):
    def setUp(self):
        super().setUp()
        self.init_repo()

    def test_status_sees_changes_made_outside_the_agent(self):
        cache = engine.ToolCache()
        cache.execute(self.ws, "git", {"args": "status -s"})
        (self.ws / "outside.txt").write_text("hi")
        out, _ = cache.execute(self.ws, "git", {"args": "status -s"})
        self.assertIn("outside.txt", out)

    def test_read_only_denies_writes(self):
        for args in (
            "branch sneaky", "branch -f sneaky", "branch -v sneaky", "branch -m renamed", "branch -D master",
            "branch --format --list sneaky", "tag v1", "tag -a v1 -m x", "tag -d v1",
            "remote add x http://example.invalid", "remote -v add x http://example.invalid",
            "diff --output=leak.txt", "diff --outp leak.txt", "log --output leak.txt",
            "-C .. status", "-c alias.status=!id status", "commit -m x",
        ):
            with self.subTest(args), self.assertRaisesRegex(ValueError, "denied"):
                self.tool("git", policy="read_only", args=args)
        self.assertFalse((self.ws / "leak.txt").exists())

    def test_read_only_allows_inspection(self):
        for args in (
            "status -s", "log --oneline -5", "diff", "show HEAD", "branch", "branch -a", "branch -vv",
            "branch --show-current", "branch --list 'm*'", "branch --contains HEAD", "branch --sort=refname",
            "tag", "tag -l 'v*'", "tag -n", "remote", "remote -v", "--no-pager log -1",
        ):
            with self.subTest(args):
                self.assertFalse(self.tool("git", policy="read_only", args=args).startswith("(exit 1"))


class MalformedArgumentTests(ToolTestCase):
    def assert_history_valid(self, messages):
        for m in messages:
            for tc in m.get("tool_calls") or []:
                self.assertIsInstance(json.loads(tc["function"]["arguments"]), dict)

    def test_turn_recovers(self):
        for bad in ('{"path": "a.t', "[1, 2]"):
            replies = [tool_call("read_file", bad), {"role": "assistant", "content": "done"}]
            messages = []
            with self.subTest(bad), mock.patch.object(engine, "chat_with_tools", side_effect=replies):
                text, _ = engine.run_tool_turn("", "", self.ws, messages, "hi", 10, 5, quiet=True)
                self.assertEqual(text, "done")
                self.assertEqual([m["role"] for m in messages], ["user", "assistant", "tool", "assistant"])
                self.assertIn("not valid JSON", messages[2]["content"])
                self.assert_history_valid(messages)

    def test_turn_gives_up_with_usable_history(self):
        messages = []
        with mock.patch.object(engine, "chat_with_tools", side_effect=lambda *a, **k: tool_call("read_file", "{")):
            with self.assertRaisesRegex(RuntimeError, "invalid tool arguments"):
                engine.run_tool_turn("", "", self.ws, messages, "hi", 10, 5, quiet=True)
        self.assertEqual(messages[-1]["role"], "tool")
        self.assert_history_valid(messages)

    def test_team_worker_recovers(self):
        events = queue.Queue()
        agent = {"url": "", "model": "", "workdir": str(self.ws), "tool_policy": "read_only"}
        replies = [tool_call("read_file", '{"path": "a.t'), {"role": "assistant", "content": "done"}]
        with mock.patch.object(engine, "chat_with_tools", side_effect=replies):
            engine._agent_worker(agent, [{"role": "user", "content": "hi"}], 10, 5, events, "a")
        last = list(events.queue)[-1]
        self.assertEqual(last[0], "done", last)
        self.assert_history_valid(last[4])


if __name__ == "__main__":
    unittest.main()
