"""Runs the agent's commands with bubblewrap, so that they can only reach the workspace.

A command sees the system's programs, the workspace, and the paths that `policy.toml` lists under
`[sandbox]`. The rest of the home folder, other users' files, the environment variables of this
process, its processes and the sockets of system services are not there. Only the workspace and
the paths in `writable` keep changes; `/tmp` and the home folder are empty and thrown away.
"""
import os
import shutil
from pathlib import Path

_ENV = ("HOME", "PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM", "TZ")

# gh reads its login file, so git must not run programs that the workspace configures while it does.
_GH_ENV = {
    "GIT_CONFIG_COUNT": "2",
    "GIT_CONFIG_KEY_0": "core.fsmonitor", "GIT_CONFIG_VALUE_0": "false",
    "GIT_CONFIG_KEY_1": "core.hooksPath", "GIT_CONFIG_VALUE_1": "/dev/null",
}


class SandboxError(RuntimeError):
    """The sandbox cannot be used, so the command was not run."""


def _git_common_dir(dot_git: Path) -> Path | None:
    """Return the repository folder behind a worktree's `.git` file.

    The workspace is writable, so its `.git` file proves nothing: the repository must point back.
    """
    try:
        link = dot_git.read_text().removeprefix("gitdir:").strip()
        git_dir = (dot_git.parent / link).resolve()
        if Path((git_dir / "gitdir").read_text().strip()).resolve() != dot_git.resolve():
            return None
        common = (git_dir / (git_dir / "commondir").read_text().strip()).resolve()
    except (OSError, ValueError):
        return None
    return common if git_dir.parent == common / "worktrees" else None


class Sandbox:
    def __init__(self, cfg: dict):
        self.enabled = bool(cfg.get("enabled", True))
        self._network = bool(cfg.get("network", True))
        self._readable = [self._path(p) for p in cfg.get("readable", [])]
        self._writable = [self._path(p) for p in cfg.get("writable", [])]
        self._tools = {name: [self._path(p) for p in paths] for name, paths in cfg.get("tools", {}).items()}
        self._env = (*_ENV, *cfg.get("env", []))

    @staticmethod
    def _path(raw: str) -> str:
        path = os.path.expanduser(raw)
        if not os.path.isabs(path):
            raise ValueError(f"[sandbox] paths must be absolute or start with ~: {raw}")
        return path

    def wrap(
        self, argv: list[str], workdir: Path, tool: str, readable: tuple[Path, ...] = (), read_only: bool = False
    ) -> tuple[list[str], dict[str, str] | None]:
        """Return the command line that runs `argv` for `tool` in the sandbox, and its environment.

        bwrap must be started with that environment too: a command can read bwrap's own from /proc.
        """
        if not self.enabled:
            return argv, None
        bwrap = shutil.which("bwrap")
        if bwrap is None:
            raise SandboxError(
                "not run: commands need the bubblewrap sandbox and `bwrap` is not installed "
                "(on Debian or Ubuntu: apt install bubblewrap)"
            )
        workdir, home = workdir.resolve(), Path.home().resolve()
        if home.is_relative_to(workdir):
            raise SandboxError(f"not run: the workspace {workdir} contains your home folder; use a project folder")

        cmd = [bwrap, "--unshare-all", "--die-with-parent", "--new-session"]
        if self._network:
            cmd.append("--share-net")
        env = {name: os.environ[name] for name in self._env if name in os.environ}
        if tool == "gh":
            env |= _GH_ENV

        cmd += ["--ro-bind", "/usr", "/usr", "--ro-bind", "/etc", "/etc"]
        for name in ("bin", "sbin", "lib", "lib32", "lib64"):
            system = Path("/", name)
            if system.is_symlink():
                cmd += ["--symlink", os.readlink(system), str(system)]
            elif system.is_dir():
                cmd += ["--ro-bind", str(system), str(system)]
        cmd += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--dir", str(home)]
        resolv = os.path.realpath("/etc/resolv.conf")
        if self._network and not resolv.startswith("/etc/"):
            cmd += ["--ro-bind-try", resolv, resolv]

        for path in (*self._readable, *self._tools.get(tool, []), *map(str, readable)):
            cmd += ["--ro-bind-try", path, path]
        for path in self._writable:
            cmd += ["--bind-try", path, path]
        cmd += self._repository(workdir, home, writable=tool == "git" and not read_only)
        cmd += ["--ro-bind" if read_only else "--bind", str(workdir), str(workdir), "--chdir", str(workdir)]
        return [*cmd, "--", *argv], env

    @staticmethod
    def _repository(workdir: Path, home: Path, writable: bool) -> list[str]:
        """Show the repository around a workspace that is not itself the top folder of one."""
        root = next((d for d in (workdir, *workdir.parents) if (d / ".git").exists()), None)
        if root is None or home.is_relative_to(root):
            return []
        bind = "--bind" if writable else "--ro-bind"
        dot_git, args = root / ".git", []
        if root != workdir:
            args += ["--ro-bind", str(root), str(root)]
            if dot_git.is_dir() and not dot_git.is_symlink():
                args += [bind, str(dot_git), str(dot_git)]
        if dot_git.is_file():
            common = _git_common_dir(dot_git)
            if common is not None:
                args += [bind, str(common), str(common)]
        return args
