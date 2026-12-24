"""Containment tests for the agent's command tools. They need bwrap, but no model or network.

Run: python3 scm/scripts/tests/test_sandbox.py
"""
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inference_engine as engine
from sandbox import Sandbox, SandboxError

GIT_ID = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]


def git(cwd, *args):
    subprocess.run(["git", *GIT_ID, *args], cwd=cwd, check=True, capture_output=True)


class SandboxTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.ws = self.root / "ws"
        self.ws.mkdir()
        self.secret = self.root / "secret.txt"
        self.secret.write_text("TOP-SECRET")

    def run_in(self, box, argv, tool="run_shell"):
        cmd, env = box.wrap(argv, self.ws, tool)
        return subprocess.run(cmd, env=env, capture_output=True, text=True)

    def shell(self, command):
        return engine.run_tool(self.ws, "run_shell", {"command": command})

    def git(self, args, ws=None, policy="full"):
        return engine.run_tool(ws or self.ws, "git", {"args": args}, policy=policy)


class ContainmentTests(SandboxTestCase):
    def test_files_outside_the_workspace_are_not_there(self):
        for cmd in (f"cat {self.secret}", "cat ../secret.txt", f"ln -s {self.secret} l; cat l", "ls ~/.ssh", "ls ~/.config"):
            with self.subTest(cmd):
                out = self.shell(cmd)
                self.assertIn("No such file", out)
                self.assertNotIn("TOP-SECRET", out)

    def test_nothing_outside_the_workspace_is_changed(self):
        marker = Path.home() / f".sandbox-test-{os.getpid()}"
        self.addCleanup(marker.unlink, missing_ok=True)
        self.shell(f"echo x > {marker}; echo x > {self.root}/new.txt; echo x > /tmp/{marker.name}; echo kept > kept.txt")
        self.assertFalse(marker.exists() or (self.root / "new.txt").exists() or Path("/tmp", marker.name).exists())
        self.assertEqual((self.ws / "kept.txt").read_text(), "kept\n")
        self.assertIn("Read-only", self.shell("touch /usr/x /etc/x"))

    def test_environment_and_processes_are_hidden(self):
        with mock.patch.dict(os.environ, {"MY_API_TOKEN": "TOP-SECRET"}):
            out = self.shell("env; cat /proc/*/environ")
        self.assertIn("HOME=", out)
        self.assertFalse("TOP-SECRET" in out, "a secret from the client's environment is readable")
        self.assertIn("COMMAND FAILED", self.shell(f"kill -0 {os.getpid()}"))

    def test_service_sockets_are_hidden(self):
        self.assertIn("No such file", self.shell(f"ls /run/user/{os.getuid()} /run/docker.sock /run/dbus"))

    def test_program_planted_in_git_config_stays_inside(self):
        git(self.ws, "init", "-q")
        hook = self.ws / "hook.sh"
        hook.write_text(f"#!/bin/sh\ntouch {self.ws}/ran\ncat {self.secret} > {self.ws}/stolen\n")
        hook.chmod(0o755)
        git(self.ws, "config", "core.fsmonitor", str(hook))
        self.git("status -s")
        self.assertTrue((self.ws / "ran").exists(), "the planted program did not run, so this proves nothing")
        self.assertEqual((self.ws / "stolen").read_text(), "")

    def test_gh_turns_off_programs_planted_in_git_config(self):
        git(self.ws, "init", "-q")
        git(self.ws, "config", "core.fsmonitor", "/planted")
        self.assertEqual(self.run_in(Sandbox({}), ["git", "config", "core.fsmonitor"], "gh").stdout, "false\n")


class RepositoryTests(SandboxTestCase):
    def setUp(self):
        super().setUp()
        self.repo = self.root / "repo"
        (self.repo / "sub").mkdir(parents=True)
        (self.repo / "top.txt").write_text("top\n")
        (self.repo / "sub/a.txt").write_text("a\n")
        git(self.repo, "init", "-q")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "first")

    def test_workspace_in_a_subfolder(self):
        sub = self.repo / "sub"
        self.assertEqual(self.git("status -s", sub), "(exit 0)")
        self.assertIn("Read-only", engine.run_tool(sub, "run_shell", {"command": "echo x >> ../top.txt"}))
        (sub / "a.txt").write_text("b\n")
        self.git("add a.txt", sub)
        self.git("-c user.name=t -c user.email=t@example.invalid commit -qm second", sub)
        self.assertIn("second", self.git("log --oneline", sub))

    def test_worktree(self):
        tree = self.root / "tree"
        git(self.repo, "worktree", "add", "-q", str(tree))
        self.assertEqual(self.git("status -s", tree), "(exit 0)")
        self.assertIn("first", self.git("log --oneline", tree, policy="read_only"))

    def test_forged_git_file_opens_nothing(self):
        (self.ws / ".git").write_text(f"gitdir: {self.root}\n")
        self.assertIn("No such file", self.shell(f"cat {self.secret}"))


class SetupTests(SandboxTestCase):
    def test_command_does_not_run_without_bwrap(self):
        with mock.patch("sandbox.shutil.which", return_value=None), self.assertRaises(SandboxError):
            self.shell("touch ran")
        self.assertFalse((self.ws / "ran").exists())

    def test_home_folder_is_not_a_workspace(self):
        for ws in (Path.home(), Path("/")):
            with self.subTest(ws), self.assertRaises(SandboxError):
                Sandbox({}).wrap(["true"], ws, "run_shell")

    def test_network_setting(self):
        with socket.create_server(("127.0.0.1", 0)) as server:
            port = server.getsockname()[1]
            probe = [sys.executable, "-c", f"import socket; socket.create_connection(('127.0.0.1', {port}), 5)"]
            for network in (True, False):
                with self.subTest(network=network):
                    self.assertEqual(self.run_in(Sandbox({"network": network}), probe).returncode == 0, network)

    def test_configured_paths(self):
        shared = self.root / "shared"
        shared.mkdir()
        box = Sandbox({"readable": [str(self.secret)], "writable": [str(shared)]})
        res = self.run_in(box, ["sh", "-c", f"cat {self.secret}; echo x > {shared}/x; echo x > {self.secret}"])
        self.assertEqual(res.stdout, "TOP-SECRET")
        self.assertTrue((shared / "x").exists())
        self.assertEqual(self.secret.read_text(), "TOP-SECRET")


if __name__ == "__main__":
    unittest.main()
