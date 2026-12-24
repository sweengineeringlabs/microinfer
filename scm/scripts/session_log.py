"""Per-session audit log for the agent client: one private JSON-lines file per session."""
import json
import os
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

MASK = "[REDACTED]"
_MAX_FIELD = 20_000
_FILE_RE = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{8}\.jsonl")
_SECRET_NAME = r"(?:password|passwd|secret|token(?!s)|api[_-]?key|access[_-]?key|private[_-]?key)"
_SECRET_NAME_RE = re.compile(_SECRET_NAME, re.IGNORECASE)
_SECRET_PATTERNS = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.DOTALL), MASK),
    (re.compile(r"(?i)(authorization[\"']?\s*[:=]\s*[\"']?(?:bearer|basic|token)\s+)[^\s\"']+"), rf"\1{MASK}"),
    (re.compile(r"(?i)(\bbearer\s+)[\w.~+/=-]{12,}"), rf"\1{MASK}"),
    (re.compile(r"(://[^/\s:@]{1,200}:)[^/\s@]{1,500}(@)"), rf"\1{MASK}\2"),
    (
        re.compile(
            r"\b(?:sk-[\w-]{16,}|gh[pousr]_\w{20,}|github_pat_\w{20,}|hf_\w{20,}|glpat-[\w-]{16,}"
            r"|xox[abprs]-[\w-]{10,}|AKIA[0-9A-Z]{16}|AIza[\w-]{30,}|(?<!-)eyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]*)"
        ),
        MASK,
    ),
    (
        # Starts at the keyword and bounds the repeats: a leading [\w-]* is quadratic on long unbroken text.
        re.compile(rf"(?i)({_SECRET_NAME}[\w-]{{0,40}}[\"']?\s{{0,20}}[:=]\s{{0,20}})(\"[^\"\n]*\"|'[^'\n]*'|[^\s\"',;}}]+)"),
        rf"\1{MASK}",
    ),
]


def _env_secrets() -> list[str]:
    return sorted(
        (v for k, v in os.environ.items() if len(v) >= 8 and _SECRET_NAME_RE.search(k) and not v.startswith("/")),
        key=len, reverse=True,
    )


def redact(text: str) -> str:
    """Mask common secret formats. Best effort: it cannot recognise every secret."""
    for value in _env_secrets():
        text = text.replace(value, MASK)
    for pattern, repl in _SECRET_PATTERNS:
        text = pattern.sub(repl, text)
    return text


def _clean(value, key: str = ""):
    if isinstance(value, str):
        if key and _SECRET_NAME_RE.search(key):
            return MASK
        text = redact(value)  # before shortening, so a cut cannot hide part of a secret
        if len(text) > _MAX_FIELD:
            half = _MAX_FIELD // 2
            text = f"{text[:half]}\n[... {len(text) - 2 * half} characters omitted ...]\n{text[-half:]}"
        return text
    if isinstance(value, dict):
        return {str(k): _clean(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v, key) for v in value]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _clean(str(value), key)


class SessionLog:
    """Append-only event log. The file is created on the first event.

    A logging failure is reported once and never interrupts the agent.
    """

    def __init__(self, directory: Path | None, retention_days: float = 30, **meta):
        self.id = uuid.uuid4().hex[:8]
        self.path = None
        if directory is not None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            self.path = Path(directory).expanduser() / f"{stamp}-{self.id}.jsonl"
        self._retention_days = retention_days
        self._meta = meta
        self._fd: int | None = None
        self._seq = 0
        self._lock = threading.Lock()

    def event(self, kind: str, **fields) -> None:
        with self._lock:
            if self.path is None:
                return
            try:
                if self._fd is None:
                    self._open()
                    self._write("session_start", {**self._meta, "pid": os.getpid()})
                self._write(kind, fields)
            except (OSError, ValueError, TypeError) as exc:
                print(f"warning: session logging stopped: {exc}", file=sys.stderr)
                self.path = None

    def tool_call(self, call_id: str, name: str, args: dict, **fields) -> None:
        """Log a call before it runs, so a crash still leaves a record of it."""
        self.event("tool_call", call_id=call_id, tool=name, args=args, **fields)

    def tool_result(self, call_id: str, name: str, output: str, seconds: float, **fields) -> None:
        exit_match = re.match(r"\(exit (\d+|-\d+)\)", output)
        if output.startswith("error:"):
            status, code = "error", None
        elif output.startswith("(stopped: "):
            status, code = "stopped", None
        elif exit_match:
            code = int(exit_match.group(1))
            status = "ok" if code == 0 else "failed"
        else:
            status, code = "ok", 0 if name in ("run_shell", "git", "gh", "swartch") else None
        self.event(
            "tool_result", call_id=call_id, tool=name, status=status, exit_code=code,
            seconds=round(seconds, 3), output=output, **fields,
        )

    def close(self) -> None:
        with self._lock:
            if self._fd is not None:
                try:
                    self._write("session_end", {})
                except OSError:
                    pass
                os.close(self._fd)
                self._fd = None
            self.path = None

    def _open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._prune()
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND | getattr(os, "O_CLOEXEC", 0)
        self._fd = os.open(self.path, flags, 0o600)

    def _write(self, kind: str, fields: dict) -> None:
        self._seq += 1
        now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        record = {"ts": now, "session": self.id, "seq": self._seq, "event": kind, **_clean(fields)}
        data = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8", errors="replace")
        while data:
            data = data[os.write(self._fd, data):]

    def _prune(self) -> None:
        """Delete this client's own logs older than the retention period (0 keeps them forever)."""
        if self._retention_days <= 0:
            return
        cutoff = time.time() - self._retention_days * 86400
        for p in self.path.parent.iterdir():
            try:
                if _FILE_RE.fullmatch(p.name) and not p.is_symlink() and p.is_file() and p.stat().st_mtime < cutoff:
                    p.unlink()
            except OSError:
                continue


class LoggedEvents:
    """Wrap a team event queue so that an agent's final outcome is also logged."""

    def __init__(self, events, log: SessionLog, agent: str):
        self._events, self._log, self._agent = events, log, agent

    def put(self, ev: tuple) -> None:
        if ev[0] == "done":
            self._log.event("reply", agent=self._agent, text=ev[2], seconds=round(ev[3], 1))
        elif ev[0] in ("error", "cancelled"):
            self._log.event(ev[0], agent=self._agent, text=ev[2])
        self._events.put(ev)
