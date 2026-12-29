#!/usr/bin/env python3
"""Unified inference client & benchmark suite (native_rust vs llama_cpp vs ollama)."""
import argparse
import atexit
import html
import itertools
import json
import os
import queue
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sandbox import Sandbox
from session_log import LoggedEvents, SessionLog

try:
    import readline as _readline
except ImportError:
    _readline = None

if _readline is not None:
    _HIST_PATH = Path.home() / ".inference_engine_history"
    try:
        if _HIST_PATH.exists():
            _readline.read_history_file(str(_HIST_PATH))
        _readline.set_history_length(500)
        atexit.register(_readline.write_history_file, str(_HIST_PATH))
    except OSError:
        pass

PORTS_TO_PROBE = (8080, 8081, 8082, 8083, 8084, 8085)
INFER_URL = "http://127.0.0.1:8080/v1/chat/completions"
LLAMA_CPP_URL = "http://127.0.0.1:8081/v1/chat/completions"
OLLAMA_URL = "http://127.0.0.1:11434/v1/chat/completions"
DEFAULT_MODEL = "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M"
KNOWN_SCRIPT_MODELS = [
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M",
    "qwen4-35b-a3b-q4_k_m",
    "qwen3.8-flash-next-q4_k_m",
]
DEFAULT_OLLAMA_MODEL = "nvidia-nemotron-3.5-bolt-e4b-q8_0"

ALL_BACKENDS = ["native_rust", "llama_cpp", "ollama"]

DEFAULT_ESSAY_PROMPTS = [
    "We are building a pure-Rust native inference engine targeting superior CPU inference engine parity and beyond. What is your opinion on building a native Rust inference engine from scratch versus relying on C++ bindings, and what architectural tradeoffs matter most for throughput and latency?",
]

DEFAULT_TOOL_PROMPTS = [
    "what is your name?",
    "Run pwd using run_shell",
]

USE_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
CYAN = "\x1b[36m" if USE_COLOR else ""
GREEN = "\x1b[32m" if USE_COLOR else ""
YELLOW = "\x1b[33m" if USE_COLOR else ""
RED = "\x1b[31m" if USE_COLOR else ""
DIM = "\x1b[2m" if USE_COLOR else ""
BOLD = "\x1b[1m" if USE_COLOR else ""
RESET = "\x1b[0m" if USE_COLOR else ""


class Spinner:
    """Non-blocking terminal spinner with live elapsed timer."""

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, label: str = "thinking"):
        self.label = label
        self._stop = threading.Event()
        self._thread = None
        self._t0 = 0.0

    def __enter__(self):
        self._t0 = time.time()
        if sys.stdout.isatty():
            self._thread = threading.Thread(target=self._spin, daemon=True)
            self._thread.start()
        return self

    def _spin(self):
        for ch in itertools.cycle(self.FRAMES):
            if self._stop.is_set():
                break
            elapsed = time.time() - self._t0
            sys.stdout.write(f"\r\x1b[2K{DIM}{ch} {self.label}... {elapsed:.1f}s{RESET}")
            sys.stdout.flush()
            self._stop.wait(0.1)

    def stop(self):
        if not self._stop.is_set():
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=0.5)
                sys.stdout.write("\r\x1b[2K")
                sys.stdout.flush()

    def __exit__(self, *_):
        self.stop()


def render_progress(done: int, total: int, label: str, elapsed: float):
    width = 24
    frac = done / max(total, 1)
    filled = int(width * frac)
    bar = "█" * filled + "░" * (width - filled)
    pct = int(frac * 100)
    line = f"[{CYAN}{bar}{RESET}] {done}/{total} ({pct}%) | {label} | {DIM}{elapsed:.1f}s{RESET}"
    if sys.stdout.isatty():
        sys.stdout.write(f"\r\x1b[2K{line}")
        if done >= total:
            sys.stdout.write("\n")
        sys.stdout.flush()
    else:
        print(line)


def format_request_error(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        detail = f"HTTP {exc.code} {exc.reason}".strip()
        try:
            body = exc.read().decode("utf-8", errors="replace")
            payload = json.loads(body)
            msg = (payload.get("error") or {}).get("message")
            if msg:
                detail = f"HTTP {exc.code}: {msg}"
        except Exception:
            pass
        return detail
    return str(exc)


def detect_infer_backend() -> str | None:
    log_path = Path("/tmp/infer.log")
    if not log_path.exists():
        return None
    try:
        for line in reversed(log_path.read_text(errors="replace").splitlines()[-200:]):
            if "Model backend:" in line:
                return line.split("Model backend:", 1)[1].strip()
    except OSError:
        pass
    return None


def list_ollama_models() -> list[str]:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as r:
            data = json.load(r)
            return [m["name"] for m in data.get("models", []) if "name" in m]
    except Exception:
        return []


def probe_live_endpoints(ports: tuple[int, ...] = PORTS_TO_PROBE) -> list[tuple[str, str]]:
    """Return [(chat_url, model_id), ...] for responsive local OpenAI-compatible servers."""
    found = []
    for port in ports:
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{base}/v1/models", timeout=0.35) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            items = data.get("data") or []
            if items and items[0].get("owned_by") == "llamacpp":
                continue
            model_id = items[0].get("id", "unknown") if items else "unknown"
            found.append((f"{base}/v1/chat/completions", model_id))
        except Exception:
            pass
    return found


def discover_local_ggufs() -> list[tuple[str, Path]]:
    """Return [(model_id, gguf_path), ...] from LLMODEL_MODELS_DIR or ~/models."""
    models_dir = Path(os.environ.get("LLMODEL_MODELS_DIR") or (Path.home() / "models")).expanduser()
    if not models_dir.is_dir():
        return []
    found = []
    for p in sorted(models_dir.glob("*.gguf")):
        if p.name.endswith("-mmproj.gguf"):
            continue
        found.append((p.stem, p))
    return found


def find_infer_binary() -> str | None:
    found = shutil.which("inf")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "inf"
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return str(local_bin)
    return None


def find_llama_server_binary() -> str | None:
    found = shutil.which("llama-server")
    if found:
        return found
    for cand in (Path("/usr/local/lib/ollama/llama-server"), Path.home() / ".local" / "bin" / "llama-server"):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def probe_endpoint(url: str) -> str | None:
    """Return model_id if an OpenAI-compatible server responds at `url`, else None."""
    base = url.rsplit("/v1/", 1)[0]
    try:
        with urllib.request.urlopen(f"{base}/v1/models", timeout=0.35) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = data.get("data") or []
        return items[0].get("id", "unknown") if items else "unknown"
    except Exception:
        return None


def start_llama_server(
    gguf_path: Path,
    model_id: str,
    port: int = 8081,
    timeout: int | None = 0,
    ctx_size: int | None = None,
) -> str:
    """Start `llama-server -m <gguf> --port <port> -c <ctx_size>` and wait for /health."""
    ctx_val = int(ctx_size if ctx_size is not None else _DEFAULT_CTX_SIZE)
    llama_bin = find_llama_server_binary()
    if not llama_bin:
        raise RuntimeError(
            f"llama-server binary not found on PATH or /usr/local/lib/ollama/llama-server; start manually:\n"
            f"  llama-server -m {gguf_path} --port {port} -c {ctx_val}"
        )
    log_path = Path.home() / f"llama_server_{port}.log"
    log_file = open(log_path, "ab")
    proc = subprocess.Popen(
        [llama_bin, "-m", str(gguf_path), "--port", str(port), "-c", str(ctx_val)],
        stdin=subprocess.DEVNULL,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log_file.close()
    health_url = f"http://127.0.0.1:{port}/health"
    chat_url = f"http://127.0.0.1:{port}/v1/chat/completions"
    sp = Spinner(f"starting llama-server ({model_id}) on :{port}")
    sp.__enter__()
    wait_secs = timeout if (timeout and timeout > 0) else 600
    deadline = time.time() + wait_secs
    try:
        while time.time() < deadline:
            if proc.poll() is not None:
                tail = ""
                try:
                    tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-10:])
                except OSError:
                    pass
                raise RuntimeError(f"llama-server exited ({proc.returncode}); see {log_path}\n{tail}")
            try:
                with urllib.request.urlopen(health_url, timeout=1.0) as r:
                    if r.status == 200:
                        return chat_url
            except Exception:
                pass
            time.sleep(0.5)
    except KeyboardInterrupt:
        proc.terminate()
        raise
    finally:
        sp.stop()
    raise RuntimeError(f"timed out waiting for {health_url}; see {log_path}")


def _resolve_agentic_workspace(raw: str | None, default_name: str = "default") -> Path:
    """Resolve workspace under ~/agentic_workspace/<name> (or explicit path) and auto-create."""
    base = (Path.home() / "agentic_workspace").resolve()
    val = (raw or "").strip()
    if not val:
        target = base
    elif val.startswith(("~", "/")) or (len(val) > 1 and val[1] == ":"):
        target = Path(val).expanduser().resolve()
    else:
        target = (base / val).resolve()
    target.mkdir(parents=True, exist_ok=True)
    return target


def _http_timeout(timeout: int | None) -> int | None:
    return None if (timeout is None or timeout <= 0) else timeout


def _is_port_free(port: int) -> bool:
    """Return True if 127.0.0.1:<port> can be bound (no existing server listening)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def start_infer_server(gguf_path: Path, model_id: str, port: int, timeout: int | None = 0) -> str:
    """Start `inf serve --model <gguf> --port <port>` and wait for /v1/models."""
    if not _is_port_free(port):
        raise RuntimeError(f"port {port} is already in use by another process")
    infer_bin = find_infer_binary()
    if not infer_bin:
        raise RuntimeError(
            f"inf binary not found on PATH or ~/.local/bin/inf; start manually:\n"
            f"  inf serve --model {gguf_path} --port {port}"
        )
    log_path = Path.home() / f"infer_serve_{model_id}.log"
    log_file = open(log_path, "ab")
    proc = subprocess.Popen(
        [infer_bin, "serve", "--model", str(gguf_path), "--port", str(port)],
        stdin=subprocess.DEVNULL,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log_file.close()
    models_url = f"http://127.0.0.1:{port}/v1/models"
    chat_url = f"http://127.0.0.1:{port}/v1/chat/completions"
    sp = Spinner(f"starting {model_id} on :{port}")
    sp.__enter__()
    wait_secs = timeout if (timeout and timeout > 0) else 600
    deadline = time.time() + wait_secs
    try:
        while time.time() < deadline:
            if proc.poll() is not None:
                tail = ""
                try:
                    tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-10:])
                except OSError:
                    pass
                raise RuntimeError(f"inf serve exited ({proc.returncode}); see {log_path}\n{tail}")
            try:
                with urllib.request.urlopen(models_url, timeout=1.0) as r:
                    if r.status == 200:
                        data = json.loads(r.read().decode("utf-8"))
                        items = data.get("data") or []
                        if items and items[0].get("owned_by") != "llamacpp":
                            return chat_url
            except Exception:
                pass
            time.sleep(0.5)
    except KeyboardInterrupt:
        proc.terminate()
        raise
    finally:
        sp.stop()
    raise RuntimeError(f"timed out waiting for {models_url}; see {log_path}")


def default_url_for(backend: str, llama_cpp_url: str | None = None) -> str:
    if backend == "ollama":
        return OLLAMA_URL
    if backend == "llama_cpp":
        if llama_cpp_url:
            return llama_cpp_url
        active = detect_infer_backend()
        return INFER_URL if active == "llama_cpp" else LLAMA_CPP_URL
    return INFER_URL


def prompt_dropdown(
    title: str,
    options: list[tuple[str, str]],
    default_idx: int = 0,
    page_size: int = 10,
    allow_back: bool = False,
) -> int | None:
    """Interactive arrow-key dropdown with pagination (←/→), search (/), and optional Esc back."""
    if not options:
        return 0
    default_idx = max(0, min(default_idx, len(options) - 1))

    if sys.stdin.isatty() and sys.stdout.isatty():
        try:
            import termios
            import tty

            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            print(f"\n{BOLD}{title}{RESET}")

            query = ""
            searching = False
            filtered = list(range(len(options)))
            cursor = filtered.index(default_idx) if default_idx in filtered else 0
            lines_rendered = 0

            def _apply_filter(keep_orig: int | None = None) -> None:
                nonlocal filtered, cursor
                q = query.lower()
                if not q:
                    filtered = list(range(len(options)))
                else:
                    filtered = [
                        i for i, (lbl, det) in enumerate(options)
                        if q in lbl.lower() or q in det.lower()
                    ]
                if keep_orig is not None and keep_orig in filtered:
                    cursor = filtered.index(keep_orig)
                else:
                    cursor = 0

            def _render() -> None:
                nonlocal lines_rendered
                if lines_rendered > 0:
                    sys.stdout.write(f"\x1b[{lines_rendered}A")

                total_matches = len(filtered)
                total_pages = max(1, (total_matches + page_size - 1) // page_size)
                page = (cursor // page_size) if total_matches else 0
                start = page * page_size
                end = min(start + page_size, total_matches)

                term_cols = max(40, shutil.get_terminal_size((120, 24)).columns)
                max_vis = term_cols - 2

                rows: list[str] = []
                if total_matches == 0:
                    msg = f"  (no matches for '{query}')"[:max_vis]
                    rows.append(f"  {DIM}{msg[2:]}{RESET}")
                else:
                    for pos in range(start, end):
                        orig_i = filtered[pos]
                        label, detail = options[orig_i]
                        is_sel = pos == cursor
                        prefix_plain = f"  {'▸' if is_sel else ' '} {pos + 1}) "
                        avail = max(4, max_vis - len(prefix_plain))
                        vis_label = label[:avail] if len(label) <= avail else (label[: max(1, avail - 1)] + "…")
                        rem = avail - len(vis_label) - 2
                        vis_det = ""
                        if detail and rem > 3:
                            vis_det = detail if len(detail) <= rem else (detail[: rem - 1] + "…")
                        prefix = f"{CYAN}▸{RESET}" if is_sel else " "
                        hl = f"{BOLD}{CYAN}{vis_label}{RESET}" if is_sel else vis_label
                        det = f"  {DIM}{vis_det}{RESET}" if vis_det else ""
                        rows.append(f"  {prefix} {pos + 1}) {hl}{det}")

                while len(rows) < min(page_size, len(options)):
                    rows.append("")

                def _fit_chips(chips: list[tuple[str, str]]) -> str:
                    parts: list[str] = []
                    used = 0
                    budget = max(10, max_vis - 2)
                    for col, txt in chips:
                        sep = "  " if parts else ""
                        need = len(sep) + len(txt)
                        if used + need > budget:
                            break
                        parts.append(f"{sep}{col}{txt}{RESET}")
                        used += need
                    return "  " + "".join(parts)

                if searching or query:
                    chips = [
                        (f"{BOLD}{CYAN}" if searching else YELLOW, f"/{query}"),
                        (DIM, f"({total_matches}/{len(options)})"),
                        (YELLOW, f"Pg {page + 1}/{total_pages}"),
                        (CYAN, "↑/↓"), (DIM, "move"),
                        (CYAN, "←/→"), (DIM, "page"),
                        (CYAN, "⌫"), (DIM, "edit"),
                        (CYAN, "Esc"), (DIM, "clear"),
                        (GREEN, "Enter"), (DIM, "select"),
                    ]
                    footer = _fit_chips(chips)
                else:
                    chips = [
                        (YELLOW, f"Page {page + 1}/{total_pages} ({len(options)})"),
                        (CYAN, "↑/↓"), (DIM, "move"),
                        (CYAN, "←/→"), (DIM, "page"),
                        (CYAN, "/"), (DIM, "search"),
                    ]
                    if allow_back:
                        chips.extend([(CYAN, "Esc"), (DIM, "back")])
                    chips.extend([(GREEN, "Enter"), (DIM, "select")])
                    footer = _fit_chips(chips)
                rows.append(footer)

                for line in rows:
                    sys.stdout.write(f"\x1b[2K{line}\n")
                sys.stdout.flush()
                lines_rendered = len(rows)

            _render()
            try:
                import select as _sel
                tty.setcbreak(fd)
                while True:
                    bch = os.read(fd, 1)
                    if not bch:
                        break
                    ch = bch.decode("utf-8", errors="ignore")
                    if ch in ("\r", "\n"):
                        if filtered:
                            return filtered[cursor]
                        continue
                    if ch == "\x03":
                        raise KeyboardInterrupt
                    if ch == "\x1b":
                        # Distinguish bare Esc vs arrow/page escape sequence on unbuffered fd
                        if _sel.select([fd], [], [], 0.15)[0]:
                            b1 = os.read(fd, 1)
                            b2 = os.read(fd, 1) if _sel.select([fd], [], [], 0.15)[0] else b""
                            seq = (b1 + b2).decode("utf-8", errors="ignore")
                            if seq in ("[A", "OA") and filtered:
                                cursor = (cursor - 1) % len(filtered)
                            elif seq in ("[B", "OB") and filtered:
                                cursor = (cursor + 1) % len(filtered)
                            elif seq in ("[C", "OC") and filtered:
                                total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
                                next_page = ((cursor // page_size) + 1) % total_pages
                                cursor = min(next_page * page_size, len(filtered) - 1)
                            elif seq in ("[D", "OD") and filtered:
                                total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
                                prev_page = ((cursor // page_size) - 1) % total_pages
                                cursor = min(prev_page * page_size, len(filtered) - 1)
                        else:
                            if searching or query:
                                keep = filtered[cursor] if filtered else None
                                query = ""
                                searching = False
                                _apply_filter(keep)
                            elif allow_back:
                                return None
                    elif searching:
                        if ch in ("\x7f", "\x08"):
                            if query:
                                query = query[:-1]
                                _apply_filter()
                            else:
                                searching = False
                        elif ch.isprintable():
                            query += ch
                            _apply_filter()
                    else:
                        if ch == "/":
                            searching = True
                        elif ch in ("b", "B") and allow_back:
                            return None
                        elif ch in ("k", "K") and filtered:
                            cursor = (cursor - 1) % len(filtered)
                        elif ch in ("j", "J") and filtered:
                            cursor = (cursor + 1) % len(filtered)
                        elif ch.isdigit() and 1 <= int(ch) <= min(9, len(filtered)):
                            cursor = int(ch) - 1
                            _render()
                            return filtered[cursor]

                    _render()
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
        except Exception:
            pass

    print(f"\n{BOLD}{title}{RESET}")
    for i, (label, detail) in enumerate(options, 1):
        det = f"  {DIM}{detail}{RESET}" if detail else ""
        print(f"  {CYAN}{i}){RESET} {label}{det}")
    back_opt = ", b=back" if allow_back else ""
    sel = input(f"\n{CYAN}choice [1-{len(options)}, default={default_idx + 1}{back_opt}]>{RESET} ").strip()
    if allow_back and sel.lower() in ("b", "back"):
        return None
    if sel.isdigit() and 1 <= int(sel) <= len(options):
        return int(sel) - 1
    return default_idx


def _parse_backends(spec: str | None) -> list[str]:
    if not spec or spec == "all":
        return list(ALL_BACKENDS)
    return [b.strip() for b in spec.split(",") if b.strip()]


def _parse_formats(spec: str | None) -> list[str]:
    if not spec:
        return ["display"]
    if spec == "all":
        return ["display", "json", "html"]
    return [f.strip().lower() for f in spec.split(",") if f.strip()]


def _pick_backend_list(count: int) -> list[str]:
    picked = []
    remaining = list(ALL_BACKENDS)
    for idx in range(count):
        pos = prompt_dropdown(
            f"Pick backend #{idx + 1}:",
            [(b, "") for b in remaining],
            default_idx=0,
        )
        picked.append(remaining.pop(pos))
    return picked


def _select_task_suite(args, allow_back: bool = False) -> str | None:
    if getattr(args, "suite", None):
        return args.suite
    idx = prompt_dropdown(
        "Select task mode:",
        [
            ("chat / essay", "streaming multi-turn conversation"),
            ("tool_call", "agentic loop with workspace tools (read/write/edit, git/gh, swartch, web_search, fetch_url, run_shell)"),
        ],
        default_idx=0,
        allow_back=allow_back,
    )
    if idx is None:
        return None
    return "tool_call" if idx == 1 else "essay"


def _bench_wizard(args, live_infer: list[tuple[str, str]]):
    suite = getattr(args, "suite", None) or (
        "tool_call"
        if prompt_dropdown(
            "Bench suite:",
            [
                ("essay", "streaming long-form generation"),
                ("tool_call", "non-streaming multi-turn tool calling"),
            ],
            default_idx=0,
        )
        == 1
        else "essay"
    )

    sc = prompt_dropdown(
        "Bench scope:",
        [
            ("bench all", "native_rust, llama_cpp, ollama"),
            ("selected 2", "choose 2 backends"),
            ("selected 1", "choose 1 backend"),
        ],
        default_idx=0,
    )
    if sc == 1:
        backends = _pick_backend_list(2)
    elif sc == 2:
        backends = _pick_backend_list(1)
    else:
        backends = list(ALL_BACKENDS)

    model = args.model
    if not model:
        candidates: list[tuple[str, str]] = []
        seen = set()
        for url, mid in live_infer:
            if mid not in seen:
                candidates.append((mid, f"live {url.split('//')[1].split('/')[0]}"))
                seen.add(mid)
        for om in list_ollama_models():
            if om not in seen:
                candidates.append((om, "ollama"))
                seen.add(om)
        if candidates:
            candidates.append(("custom", "enter model name manually"))
            m_idx = prompt_dropdown("Select model for benchmark:", candidates, default_idx=0)
            chosen = candidates[m_idx][0]
            if chosen == "custom":
                model = input(f"\n{CYAN}model name [default={DEFAULT_MODEL}]>{RESET} ").strip() or DEFAULT_MODEL
            else:
                model = chosen
        else:
            model = input(f"\n{CYAN}model (same for all backends) [default={DEFAULT_MODEL}]>{RESET} ").strip() or DEFAULT_MODEL

    exact_native = next((u for u, m in live_infer if m == model), None)
    urls = {}
    for b in backends:
        durl = exact_native if (b == "native_rust" and exact_native) else default_url_for(b, getattr(args, "llama_cpp_url", None))
        u = input(f"{CYAN}{b} url [default={durl}]>{RESET} ").strip()
        urls[b] = u or durl

    fmt_idx = prompt_dropdown(
        "Report format:",
        [("display", ""), ("json", ""), ("html", ""), ("all", "display + json + html")],
        default_idx=0,
    )
    formats = [["display"], ["json"], ["html"], ["display", "json", "html"]][fmt_idx]
    return ("bench", suite, backends, urls, model, formats, args.prompt or [])


def _pick_backend_and_endpoint(
    label: str,
    live_infer: list[tuple[str, str]],
    args,
    allow_bench_team: bool = False,
    allow_back: bool = False,
) -> tuple[str, str, str] | None:
    """Pick (backend, url, model) for one agent or single-chat session (Esc goes back)."""
    while True:
        active = detect_infer_backend()
        active_note = f" (active on :8080: {active})" if (allow_bench_team and active) else ""
        native_detail = (
            ", ".join(f":{u.split(':')[2].split('/')[0]}={m}" for u, m in live_infer)
            if live_infer
            else "no live server on :8080..:8085"
        )
        llama_url = getattr(args, "llama_cpp_url", None) or LLAMA_CPP_URL
        llama_live_model = probe_endpoint(llama_url)
        llama_port = llama_url.split(":")[2].split("/")[0] if ":" in llama_url else "8081"
        llama_detail = (
            f":{llama_port}={llama_live_model}"
            if llama_live_model
            else f"not running on :{llama_port} (select to start llama-server)"
        )
        options = [
            ("native_rust", native_detail),
            ("llama_cpp", llama_detail),
            ("ollama", OLLAMA_URL),
        ]
        if allow_bench_team:
            options.append(("bench", "apples-to-apples across backends, sequential + progress bar"))
            options.append(("team", "2-agent split-screen conversation (same or different backends)"))

        picked = prompt_dropdown(
            f"{label}{active_note}:",
            options,
            default_idx=0,
            allow_back=allow_back,
        )
        if picked is None:
            return None
        if allow_bench_team and picked == 3:
            return ("__bench__", "", "")
        if allow_bench_team and picked == 4:
            return ("__team__", "", "")

        if picked == 2:
            models = list_ollama_models()
            model = args.model
            if not model:
                if not models:
                    print(f"{RED}error:{RESET} no Ollama models found at http://127.0.0.1:11434 (is ollama running?)")
                    continue
                m_idx = prompt_dropdown(
                    "Select Ollama model:",
                    [(m, OLLAMA_URL) for m in models],
                    default_idx=0,
                    allow_back=True,
                )
                if m_idx is None:
                    continue
                model = models[m_idx]
            return ("ollama", OLLAMA_URL, model)

        if picked == 1:
            url = llama_url
            if llama_live_model:
                model = args.model or llama_live_model
                return ("llama_cpp", url, model)
            local_ggufs = discover_local_ggufs()
            if not local_ggufs:
                print(f"{RED}error:{RESET} llama-server is not running on :{llama_port} and no GGUFs found in ~/models")
                continue
            g_idx = prompt_dropdown(
                f"llama-server not running on :{llama_port} — select GGUF to start:",
                [(mid, f"local GGUF ({p.stat().st_size / (1024 ** 3):.1f}G)") for mid, p in local_ggufs],
                default_idx=0,
                allow_back=True,
            )
            if g_idx is None:
                continue
            chosen_id, chosen_path = local_ggufs[g_idx]
            try:
                url = start_llama_server(
                    chosen_path,
                    chosen_id,
                    int(llama_port),
                    timeout=args.timeout,
                    ctx_size=getattr(args, "ctx_size", None),
                )
            except Exception as exc:
                print(f"{RED}error:{RESET} {exc}")
                continue
            return ("llama_cpp", url, args.model or chosen_id)

        local_ggufs = discover_local_ggufs()
        local_by_id = {mid: path for mid, path in local_ggufs}

        choices: list[tuple[str, str, str, Path | None]] = []
        seen_ids: set[str] = set()
        for url, mid in live_infer:
            choices.append((mid, f"running @ {url}", url, local_by_id.get(mid)))
            seen_ids.add(mid)
        for mid, path in local_ggufs:
            if mid not in seen_ids:
                size_gb = path.stat().st_size / (1024 ** 3)
                choices.append((mid, f"local GGUF ({size_gb:.1f}G, not running)", "", path))
                seen_ids.add(mid)
        for mid in KNOWN_SCRIPT_MODELS:
            if mid not in seen_ids:
                choices.append((mid, "configured model (not running / GGUF not in ~/models)", "", None))
                seen_ids.add(mid)

        if not choices:
            ports_str = ", ".join(str(p) for p in PORTS_TO_PROBE)
            print(
                f"{RED}error:{RESET} no live inf server on ports {ports_str} and no GGUFs found in ~/models "
                "(start one with: inf serve --model <gguf> --port 8080)"
            )
            continue

        ep_idx = prompt_dropdown(
            "Select model / endpoint:",
            [(mid, detail) for mid, detail, _, _ in choices],
            default_idx=0,
            allow_back=True,
        )
        if ep_idx is None:
            continue
        chosen_id, _, chosen_url, chosen_path = choices[ep_idx]
        model = args.model or chosen_id
        if not chosen_url:
            if chosen_path is None:
                print(
                    f"{RED}error:{RESET} '{chosen_id}' is not running and no GGUF was found in ~/models.\n"
                    f"Start it manually with: inf serve --model <path/to/{chosen_id}.gguf> --port 8080"
                )
                continue
            used_ports = {int(u.split(":")[2].split("/")[0]) for u, _ in live_infer}
            free_port = next((p for p in range(8080, 8100) if p not in used_ports and _is_port_free(p)), None)
            if free_port is None:
                print(f"{RED}error:{RESET} no free port available in 8080..8099")
                continue
            try:
                chosen_url = start_infer_server(chosen_path, chosen_id, free_port, timeout=args.timeout)
            except Exception as exc:
                print(f"{RED}error:{RESET} {exc}")
                continue
            live_infer.append((chosen_url, chosen_id))

        return ("native_rust", chosen_url, model)


def _configure_team_agent(
    side_label: str,
    default_role: str,
    live_infer: list[tuple[str, str]],
    args,
) -> dict | None:
    res = _pick_backend_and_endpoint(f"{side_label} backend", live_infer, args, allow_back=True)
    if res is None:
        return None
    backend, url, model = res
    role = input(f"\n{CYAN}{side_label} title/role [default={default_role}]>{RESET} ").strip() or default_role

    pol_idx = prompt_dropdown(
        f"{role} tool access:",
        [
            ("none", "chat only (no file or shell access)"),
            ("read_only", "read_file, list_files, git/gh read, swartch, web_search, fetch_url (sandboxed)"),
            ("read_write", "read_file, write_file, edit_file, list_files, git/gh, swartch, web_search, fetch_url"),
            ("full", "read_write + run_shell (sandboxed to workspace)"),
        ],
        default_idx=1,
        allow_back=True,
    )
    if pol_idx is None:
        return None
    tool_policy = ["none", "read_only", "read_write", "full"][pol_idx]

    explicit_ws = getattr(args, "workdir", None)
    default_ws = str(Path(explicit_ws).expanduser().resolve()) if explicit_ws else str((Path.home() / "agentic_workspace" / "default").resolve())
    workdir = Path(default_ws)
    if tool_policy != "none":
        ws_in = input(f"\n{CYAN}{role} workspace [default={default_ws} or folder in ~/agentic_workspace/]>{RESET} ").strip()
        if ws_in:
            workdir = _resolve_agentic_workspace(ws_in, "default")
        elif explicit_ws:
            workdir = Path(explicit_ws).expanduser().resolve()
            workdir.mkdir(parents=True, exist_ok=True)
        else:
            workdir = _resolve_agentic_workspace(None, "default")

    return {
        "name": role,
        "backend": backend,
        "url": url,
        "model": model,
        "tool_policy": tool_policy,
        "workdir": workdir,
    }


def _team_wizard(args, live_infer: list[tuple[str, str]], allow_back: bool = False):
    step = 0
    team_style = "dialogue"
    agent_a: dict | None = None
    while True:
        if step == 0:
            style_idx = prompt_dropdown(
                "Team conversation mode:",
                [
                    ("dialogue", "Project Manager directs -> Agent A & Agent B collaborate in rounds"),
                    ("compare", "Project Manager sends same prompt to both agents side-by-side"),
                ],
                default_idx=0,
                allow_back=allow_back,
            )
            if style_idx is None:
                return None
            team_style = "compare" if style_idx == 1 else "dialogue"
            step = 1
        elif step == 1:
            role_a = _POLICY_CFG.get("roles", {}).get("architect", {}).get("name", "Architect")
            cfg_a = _configure_team_agent("Agent A (Left)", role_a, live_infer, args)
            if cfg_a is None:
                step = 0
                continue
            agent_a = cfg_a
            step = 2
        else:
            role_b = _POLICY_CFG.get("roles", {}).get("senior_engineer", {}).get("name", "SeniorEngineer")
            cfg_b = _configure_team_agent("Agent B (Right)", role_b, live_infer, args)
            if cfg_b is None:
                step = 1
                continue
            return ("team", team_style, agent_a, cfg_b)


def select_mode(args):
    """Returns ('chat', ...), ('bench', ...), or ('team', ...)."""
    live_infer = probe_live_endpoints()

    if getattr(args, "team", False):
        return _team_wizard(args, live_infer)

    if getattr(args, "bench", False):
        suite = getattr(args, "suite", None) or "essay"
        backends = _parse_backends(args.bench_backends)
        model = args.model or (live_infer[0][1] if live_infer else DEFAULT_MODEL)
        formats = _parse_formats(args.report)
        exact_native = next((u for u, m in live_infer if m == model), None)
        urls = {
            b: (
                args.url
                if getattr(args, "url", None) and (b == "native_rust" or len(backends) == 1)
                else (exact_native if (b == "native_rust" and exact_native) else default_url_for(b, getattr(args, "llama_cpp_url", None)))
            )
            for b in backends
        }
        return ("bench", suite, backends, urls, model, formats, args.prompt or [])

    if args.url or args.backend:
        suite = getattr(args, "suite", None) or "essay"
        backend = args.backend or ("ollama" if "11434" in (args.url or "") else "native_rust")
        if args.url:
            url = args.url
        elif backend == "native_rust" and args.model:
            url = next((u for u, m in live_infer if m == args.model), default_url_for(backend, getattr(args, "llama_cpp_url", None)))
        elif backend == "native_rust" and live_infer:
            url = live_infer[0][0]
        else:
            url = default_url_for(backend, getattr(args, "llama_cpp_url", None))
        model = args.model or (
            DEFAULT_OLLAMA_MODEL
            if backend == "ollama"
            else (next((m for u, m in live_infer if u == url), DEFAULT_MODEL))
        )
        return ("chat", suite, backend, url, model)

    if args.prompt or not sys.stdin.isatty():
        suite = getattr(args, "suite", None) or "essay"
        url = live_infer[0][0] if live_infer else INFER_URL
        model = args.model or (live_infer[0][1] if live_infer else DEFAULT_MODEL)
        return ("chat", suite, detect_infer_backend() or "native_rust", url, model)

    while True:
        res = _pick_backend_and_endpoint("Select mode / backend", live_infer, args, allow_bench_team=True)
        backend, url, model = res
        if backend == "__bench__":
            return _bench_wizard(args, live_infer)
        if backend == "__team__":
            team_sel = _team_wizard(args, live_infer, allow_back=True)
            if team_sel is None:
                continue
            return team_sel

        suite = _select_task_suite(args, allow_back=True)
        if suite is None:
            continue
        return ("chat", suite, backend, url, model)


def emit_reports(results: list[dict], formats: list[str], suite: str, model: str):
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    payload = {"suite": suite, "model": model, "timestamp_utc": ts, "results": results}

    if "display" in formats:
        print(f"\n{BOLD}=== Bench Results ({suite} | model={model}) ==={RESET}")
        print(f"{'Backend':<14} {'Status':<10} {'Total (s)':>10} {'Prompts':>8}  Details")
        print("-" * 72)
        for r in results:
            status_col = GREEN if r["status"] == "ok" else RED
            print(
                f"{r['backend']:<14} {status_col}{r['status']:<10}{RESET} "
                f"{r['total_s']:>10.2f} {r['prompts_ok']:>3}/{r['prompts_total']:<4} {r.get('note', '')}"
            )

    if "json" in formats:
        out = Path(f"bench_{suite}_{ts}.json")
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"{GREEN}wrote JSON report:{RESET} {out.resolve()}")

    if "html" in formats:
        out = Path(f"bench_{suite}_{ts}.html")
        max_s = max((r["total_s"] for r in results if r["status"] == "ok"), default=1.0) or 1.0
        rows_html = []
        for r in results:
            w = int((r["total_s"] / max_s) * 200) if r["status"] == "ok" else 0
            badge = "#16a34a" if r["status"] == "ok" else "#dc2626"
            rows_html.append(
                f"<tr><td><b>{r['backend']}</b></td>"
                f"<td style='color:{badge}'>{r['status']}</td>"
                f"<td>{r['total_s']:.2f}s</td>"
                f"<td>{r['prompts_ok']}/{r['prompts_total']}</td>"
                f"<td><div style='background:#2563eb;height:14px;width:{w}px;border-radius:3px'></div></td>"
                f"<td>{r.get('note', '')}</td></tr>"
            )
        html = (
            "<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>Bench: {suite} ({model})</title>"
            "<style>body{font-family:system-ui,sans-serif;margin:2rem;background:#0f172a;color:#e2e8f0}"
            "table{border-collapse:collapse;width:100%;max-width:920px}th,td{padding:.6rem .8rem;border-bottom:1px solid #334155;text-align:left}"
            "th{color:#94a3b8}</style></head><body>"
            f"<h2>Bench: {suite}</h2><p>Model: <code>{model}</code> | UTC: {ts}</p>"
            "<table><thead><tr><th>Backend</th><th>Status</th><th>Total</th><th>Prompts</th><th>Relative</th><th>Note</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table></body></html>"
        )
        out.write_text(html, encoding="utf-8")
        print(f"{GREEN}wrote HTML report:{RESET} {out.resolve()}")


def warmup_endpoint(url: str, model: str, timeout: int = 120, quiet: bool = False) -> float:
    """Send a 1-token warmup request and return elapsed seconds."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "stream": False,
    }
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    sp = None if quiet else Spinner("warming up")
    if sp is not None:
        sp.__enter__()
    try:
        with urllib.request.urlopen(req, timeout=_http_timeout(timeout)) as r:
            r.read()
    finally:
        if sp is not None:
            sp.stop()
    elapsed = time.time() - t0
    if not quiet:
        print(f"{DIM}warmup={elapsed:.2f}s{RESET}")
    return elapsed


def stream_chat(url: str, model: str, messages: list, max_tokens: int, timeout: int, quiet: bool = False) -> tuple[str, float]:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
    }
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    chunks = []
    t0 = time.time()
    started = False
    sp = None if quiet else Spinner("thinking")
    if sp is not None:
        sp.__enter__()
    try:
        with urllib.request.urlopen(req, timeout=_http_timeout(timeout)) as r:
            for raw_line in r:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                data = json.loads(payload)
                delta = data.get("choices", [{}])[0].get("delta", {}).get("content")
                if delta:
                    if not quiet and not started:
                        if sp is not None:
                            sp.stop()
                        print(f"\n{GREEN}{BOLD}agent>{RESET} ", end="", flush=True)
                        started = True
                    if not quiet:
                        print(delta, end="", flush=True)
                    chunks.append(delta)
    finally:
        if sp is not None:
            sp.stop()
    elapsed = time.time() - t0
    if not quiet:
        print(f"\n  {DIM}[{elapsed:.1f}s]{RESET}")
    return "".join(chunks), elapsed


def run_essay_turn(url: str, model: str, messages: list, user_text: str, max_tokens: int, timeout: int, quiet: bool = False) -> tuple[str, float]:
    messages.append({"role": "user", "content": user_text})
    reply, elapsed = stream_chat(url, model, messages, max_tokens, timeout, quiet=quiet)
    messages.append({"role": "assistant", "content": reply})
    return reply, elapsed


def safe_path(workdir: Path, rel: str) -> Path:
    p = (workdir / rel).resolve()
    if p != workdir and workdir not in p.parents:
        raise ValueError(f"path escapes workdir: {rel}")
    return p


POLICY_PATH = Path(__file__).resolve().parent / "policy.toml"


def _load_policy_config(path: Path = POLICY_PATH) -> dict:
    if path.is_file():
        with open(path, "rb") as f:
            return tomllib.load(f)
    return {}


_POLICY_CFG = _load_policy_config()

_GIT_READ_SUBCMDS = set(
    _POLICY_CFG.get("git", {}).get(
        "read_only_subcommands",
        [
            "status", "log", "diff", "show", "branch", "tag", "rev-parse",
            "remote", "ls-files", "blame", "describe", "shortlog",
        ],
    )
)
_GIT_DELETE_FLAGS = tuple(
    _POLICY_CFG.get("git", {}).get("denied_delete_flags", ["-d", "-D", "--delete"])
)
_GH_READ_PREFIXES = tuple(
    tuple(p)
    for p in _POLICY_CFG.get("gh", {}).get(
        "read_only_prefixes",
        [
            ["status"],
            ["repo", "view"],
            ["repo", "list"],
            ["issue", "list"],
            ["issue", "view"],
            ["issue", "status"],
            ["pr", "list"],
            ["pr", "view"],
            ["pr", "status"],
            ["pr", "diff"],
            ["pr", "checks"],
            ["run", "list"],
            ["run", "view"],
            ["release", "list"],
            ["release", "view"],
            ["search"],
        ],
    )
)
_PM_NAME = _POLICY_CFG.get("roles", {}).get("pm", {}).get("name", "ProjectManager")
_PM_LABEL = _POLICY_CFG.get("roles", {}).get("pm", {}).get("prompt_label", "PM")
_DEFAULT_CTX_SIZE = int(_POLICY_CFG.get("llama_cpp", {}).get("ctx_size", 32768))
_DEFAULT_MAX_TOKENS = int(_POLICY_CFG.get("runtime", {}).get("max_tokens", 4096))
_DEFAULT_TURN_TIMEOUT = float(_POLICY_CFG.get("runtime", {}).get("turn_timeout", 1800))
_DEFAULT_SHELL_TIMEOUT = int(_POLICY_CFG.get("runtime", {}).get("shell_timeout", 600))
_LOG_CFG = _POLICY_CFG.get("logging", {})
_SANDBOX = Sandbox(_POLICY_CFG.get("sandbox", {}))
_TEAM_MAX_ROUNDS = int(_POLICY_CFG.get("runtime", {}).get("team_max_rounds", 10))
_SWARTCH_VOCAB = Path(
    os.path.expanduser(
        str(_POLICY_CFG.get("swartch", {}).get("vocabulary", "~/workspace/swarch/scm/main/config/vocabulary.toml"))
    )
)


class _HTMLTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self._skip = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs):
        if tag in ("script", "style", "noscript"):
            self._skip += 1
        elif tag in ("p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4", "pre"):
            self._parts.append("\n")

    def handle_endtag(self, tag: str):
        if tag in ("script", "style", "noscript") and self._skip > 0:
            self._skip -= 1

    def handle_data(self, data: str):
        if self._skip == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in raw.splitlines()]
        return "\n".join(ln for ln in lines if ln)


def _find_tool_binary(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for d in (Path.home() / ".local" / "bin", Path.home() / ".cargo" / "bin"):
        cand = d / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return name


def _web_search(query: str, max_results: int = 5) -> str:
    q = query.strip()
    if not q:
        raise ValueError("web_search requires a non-empty query")
    data = urllib.parse.urlencode({"q": q}).encode("utf-8")
    req = urllib.request.Request(
        "https://lite.duckduckgo.com/lite/",
        data=data,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": "Mozilla/5.0 (compatible; microinfer-agent/1.0)",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    links = re.findall(
        r'<a[^>]*class=["\']result-link["\'][^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
        body,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not links:
        links = re.findall(
            r'<a[^>]*rel=["\']nofollow["\'][^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
            body,
            flags=re.IGNORECASE | re.DOTALL,
        )
    snippets = re.findall(
        r'<td[^>]*class=["\']result-snippet["\'][^>]*>(.*?)</td>',
        body,
        flags=re.IGNORECASE | re.DOTALL,
    )
    results = []
    limit = max(1, min(int(max_results or 5), 10))
    for idx, (href, raw_title) in enumerate(links):
        if "duckduckgo.com/y.js" in href or href.startswith("/"):
            continue
        title = html.unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
        if not title:
            continue
        snip = ""
        if idx < len(snippets):
            snip = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", snippets[idx]))).strip()
        entry = f"{len(results) + 1}. {title}\n   {href}"
        if snip:
            entry += f"\n   {snip}"
        results.append(entry)
        if len(results) >= limit:
            break
    return "\n\n".join(results) if results else f"no results found for: {q}"


def _fetch_url(url: str) -> str:
    u = url.strip()
    if not u.startswith(("http://", "https://")):
        raise ValueError("fetch_url only supports http:// and https:// URLs")
    req = urllib.request.Request(
        u,
        headers={"User-Agent": "Mozilla/5.0 (compatible; microinfer-agent/1.0)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read(200_000)
            ctype = resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise RuntimeError(
                f"HTTP Error 404: Not Found for {u} — do not guess URLs; use an exact URL from web_search or run web_search first"
            ) from None
        raise
    text = raw.decode("utf-8", errors="replace")
    if "html" in ctype.lower() or "<html" in text[:512].lower():
        parser = _HTMLTextExtractor()
        parser.feed(text)
        text = parser.get_text()
    return text[:8000] or "(empty response)"


def _format_tool_action(name: str, args: dict) -> str:
    """Return a concise human-readable description of a tool action."""
    if name == "read_file":
        return f"reading {args.get('path', '?')}"
    if name == "write_file":
        return f"writing {args.get('path', '?')}"
    if name == "edit_file":
        return f"editing {args.get('path', '?')}"
    if name == "list_files":
        return f"listing {args.get('path', '.')}"
    if name == "web_search":
        return f"searching web for '{str(args.get('query', '')).strip()[:60]}'"
    if name == "fetch_url":
        return f"fetching {str(args.get('url', '')).strip()[:60]}"
    if name == "swartch":
        raw = str(args.get("args", "")).strip()
        return f"running swartch {raw[:60]}".strip()
    if name == "git":
        raw = str(args.get("args", "")).strip()
        sub = raw.split(None, 1)[0] if raw else ""
        if sub == "clone":
            return f"cloning {raw[5:].strip()[:60]}"
        if sub in ("pull", "fetch", "push", "commit", "checkout", "switch", "merge", "rebase"):
            return f"git {raw[:60]}"
        return f"executing git {raw[:60]}"
    if name == "gh":
        raw = str(args.get("args", "")).strip()
        return f"executing gh {raw[:60]}"
    if name == "run_shell":
        cmd = str(args.get("command", "")).strip()
        return f"running {cmd[:60]}"
    return f"{name} {args}"


def _new_session_log(**meta) -> SessionLog:
    enabled = _LOG_CFG.get("enabled", True)
    directory = Path(str(_LOG_CFG.get("dir", "~/.local/state/microinfer/sessions"))) if enabled else None
    return SessionLog(directory, float(_LOG_CFG.get("retention_days", 30)), **meta)


_MAX_TOOL_OUTPUT = 8000
_MAX_BAD_ARG_ROUNDS = 3
_MAX_SHELL_CAPTURE = 50_000_000

_GIT_OUTPUT_FLAG = "--output"
_GIT_LIST_FLAGS = {"--list", "-l", "--contains", "--no-contains", "--merged", "--no-merged", "--points-at"}
_GIT_REF_FLAG_RE = {
    "branch": re.compile(r"-[arvli]+|--(all|remotes|verbose|show-current|ignore-case|no-color|no-column)|--(sort|format|color|column|abbrev)=.*"),
    "tag": re.compile(r"-(l|i|n\d*)|--(ignore-case|no-color|no-column)|--(sort|format|color|column)=.*"),
}


def _is_readonly_git(parts: list[str]) -> bool:
    """Return True only if this git invocation cannot modify the repository or write files."""
    parts = list(parts)
    while parts and parts[0] in ("--no-pager", "-P"):
        parts.pop(0)
    # Other global options (-C, -c, --git-dir, ...) can leave the workspace or run commands.
    if not parts or parts[0] not in _GIT_READ_SUBCMDS:
        return False
    sub, rest = parts[0], parts[1:]
    # git accepts unambiguous abbreviations, so reject every prefix of --output.
    if any(len(f) > 2 and _GIT_OUTPUT_FLAG.startswith(f) for f in (a.split("=", 1)[0] for a in rest)):
        return False
    if sub in ("branch", "tag"):
        if any(f in rest for f in _GIT_DELETE_FLAGS):
            return False
        listing = False
        positional = False
        for a in rest:
            if a.split("=", 1)[0] in _GIT_LIST_FLAGS or (sub == "tag" and re.fullmatch(r"-n\d*", a)):
                listing = True
            elif a.startswith("-"):
                if not _GIT_REF_FLAG_RE[sub].fullmatch(a):
                    return False
            else:
                positional = True
        return listing or not positional  # a bare name would create a branch/tag
    if sub == "remote":
        words = [a for a in rest if a not in ("-v", "--verbose")]
        return not words or words[0] in ("show", "get-url")
    return True


def _clip_output(text: str, limit: int = _MAX_TOOL_OUTPUT) -> str:
    """Keep the head and tail of long command output and say how much was dropped."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters omitted ...]\n{text[-half:]}"


def _command_result(res: subprocess.CompletedProcess) -> str:
    """Format command output, always surfacing a non-zero exit code on the first line."""
    out = _clip_output((res.stdout + res.stderr).strip())
    if res.returncode != 0:
        return f"(exit {res.returncode}) COMMAND FAILED\n{out}".strip()
    return out or "(exit 0)"


_FAILED_COMMAND_RE = re.compile(r"\(exit (-?\d+)\) COMMAND FAILED")
_CLAIMS_SUCCESS_RE = re.compile(r"\b(?:succe(?:ss\w*|ed(?:s|ed)?)|pass(?:es|ed)|works?|clean(?:ly)?)\b", re.IGNORECASE)
_ADMITS_FAILURE_RE = re.compile(
    r"\b(?:fail\w*|unsuccessful\w*|errors?|errored|broken|crash\w*|unresolved)\b"
    r"|(?:\bnot|n['\u2019]t)\s+(?:\w+\s+){0,2}(?:succe\w+|pass\w*|work\w*)",
    re.IGNORECASE,
)


class FailureClaimGuard:
    """Catches a final answer that claims success although the last shell command failed.

    A turn is corrected at most once, so a wrong guess costs one extra reply and never a loop.
    """

    def __init__(self):
        self._exit_code: str | None = None
        self._used = False

    def observe(self, name: str, out: str) -> None:
        if name == "run_shell":
            m = _FAILED_COMMAND_RE.match(out)
            self._exit_code = m.group(1) if m else None

    def correction(self, answer: str) -> str | None:
        if self._used or self._exit_code is None:
            return None
        if not _CLAIMS_SUCCESS_RE.search(answer) or _ADMITS_FAILURE_RE.search(answer):
            return None
        self._used = True
        return (
            f"Your last shell command exited with code {self._exit_code}, which means it FAILED, "
            "but your answer reads as if it succeeded. Give the corrected answer now and say plainly what failed. "
            "If your claim was about something else, repeat the answer and mention the failed command."
        )


def _read_captured(f) -> str:
    """Read captured output, loading only both ends when it is very large."""
    size = f.seek(0, os.SEEK_END)
    keep = _MAX_TOOL_OUTPUT * 4
    f.seek(0)
    if size <= 2 * keep:
        return f.read().decode("utf-8", errors="replace").strip()
    head = f.read(keep).decode("utf-8", errors="replace")
    f.seek(size - keep)
    tail = f.read().decode("utf-8", errors="replace")
    half = _MAX_TOOL_OUTPUT // 2
    return f"{head[:half]}\n[... output shortened: {size} bytes in total ...]\n{tail.rstrip()[-half:]}"


def _run_shell(cmd: str, workdir: Path, timeout: float) -> str:
    """Run a shell command, stopping its whole process group on timeout or runaway output.

    Output goes to a file rather than a pipe so a background child cannot block the return.
    """
    argv, env = _SANDBOX.wrap(["/bin/sh", "-c", cmd], workdir, "run_shell", readable=(_SWARTCH_VOCAB,))
    with tempfile.TemporaryFile() as out_f:
        proc = subprocess.Popen(
            argv, env=env, cwd=workdir, stdin=subprocess.DEVNULL,
            stdout=out_f, stderr=subprocess.STDOUT, start_new_session=True,
        )
        deadline = time.monotonic() + timeout
        stopped = ""
        try:
            while True:
                try:
                    proc.wait(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if time.monotonic() >= deadline:
                    stopped = f"stopped: exceeded the {timeout:g}s time limit"
                elif os.fstat(out_f.fileno()).st_size > _MAX_SHELL_CAPTURE:
                    stopped = f"stopped: produced more than {_MAX_SHELL_CAPTURE} bytes of output"
                if stopped:
                    break
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        out = _read_captured(out_f)
    if stopped:
        return f"({stopped})\n{out}".strip()
    return _command_result(subprocess.CompletedProcess(cmd, proc.returncode, out, ""))


# Best-effort match for commands that delete or irreversibly overwrite data. It cannot see inside
# scripts or other interpreters: it protects the workspace itself, the sandbox protects the rest.
_CMD_START = r"(?:^|[;&|({`\n]|\$\()\s*(?:(?:sudo|command|exec|nohup|time|env|then|do|else|xargs)\s+(?:-\S+\s+)*|\w+=\S*\s+)*(?:/\S*/)?"
_DESTRUCTIVE_SHELL_RE = re.compile(
    _CMD_START + r"(?:(?:rm|rmdir|unlink|shred|truncate|mkfs\S*|dd|wipefs)(?=\s|$)|find\s[^;|&\n]*\s-(?:delete|exec(?:dir)?\s+(?:/\S*/)?(?:rm|shred|unlink)\b))"
    r"|\|\s*xargs\s[^;|&\n]*\b(?:rm|shred|unlink)\b"
    r"|\b(?:sh|bash|dash|zsh)\s+-\w*c\s+[\"']\s*(?:rm|rmdir|unlink|shred|truncate)\s"
    r"|\b(?:os\.(?:remove|unlink|rmdir|removedirs)|shutil\.rmtree|\.unlink|\.rmdir)\s*\("
)
_GIT_CMD_RE = re.compile(_CMD_START + r"git\s+([^;|&\n]*)")


def _is_destructive_git(parts: list[str]) -> bool:
    words = [p for p in parts if not p.startswith("-")]
    if "clean" in words[:2] and not any(p in ("-n", "--dry-run") for p in parts):
        return True
    if "reset" in words[:2] and "--hard" in parts:
        return True
    if "push" in words[:2] and any(
        p in ("-f", "-d", "--delete", "--mirror", "--prune") or p.startswith(("--force", "+", ":")) for p in parts
    ):
        return True
    if "branch" in words[:2] and "-D" in parts:
        return True
    if "stash" in words[:2] and any(w in ("drop", "clear") for w in words):
        return True
    if "restore" in words[:2] and "--staged" not in parts:
        return True
    return "checkout" in words[:2] and ("--" in parts or "." in parts or "-f" in parts)


def _needs_approval(name: str, args: dict) -> bool:
    """Return True if a tool call may destroy data and so needs the user's explicit approval."""
    if name == "run_shell":
        cmd = str(args.get("command", ""))
        return bool(_DESTRUCTIVE_SHELL_RE.search(cmd)) or any(
            _is_destructive_git(m.group(1).split()) for m in _GIT_CMD_RE.finditer(cmd)
        )
    if name == "git":
        raw = args.get("args", "")
        return _is_destructive_git(raw.split() if isinstance(raw, str) else [str(p) for p in raw])
    return False


_NOT_APPROVED = (
    "error: not run. This command may destroy data and the user has not approved it. "
    "Do not try another way to do the same thing. Tell the user exactly what you want to delete or overwrite, and ask."
)


def _ask_approval(name: str, args: dict) -> bool:
    """Ask on the terminal; anything but an explicit yes is a refusal."""
    detail = str(args.get("command") or f"{name} {args.get('args', '')}")
    # Show control characters, so a command cannot disguise itself on screen.
    shown = "".join(c if c.isprintable() or c == "\n" else repr(c)[1:-1] for c in detail)
    print(f"\n{YELLOW}{BOLD}The agent wants to run a command that may destroy data:{RESET}\n  {shown}")
    try:
        return input("Allow this once? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


class LoopGuard:
    """Detect a turn that keeps repeating tool calls and learning nothing new."""

    WARN_AFTER = 3
    STOP_AFTER = 6

    def __init__(self):
        self._seen: set[tuple[str, str, str]] = set()
        self._stale = 0

    @property
    def should_stop(self) -> bool:
        return self._stale >= self.STOP_AFTER

    def observe(self, name: str, args: dict, out: str) -> str:
        """Record a call and return its output, with a warning added when it is repetitive."""
        # Ignore decimals so timings such as "Ran 1 test in 0.003s" do not look like progress.
        sig = (name, json.dumps(args, sort_keys=True), re.sub(r"\d+\.\d+", "#", out))
        if sig in self._seen:
            self._stale += 1
        else:
            self._seen.add(sig)
            self._stale = 0
        if self._stale >= self.WARN_AFTER:
            return (
                f"{out}\n[note: the last {self._stale} tool calls repeated earlier calls with the same results. "
                "Try a different approach, or give your final answer and say what is unresolved.]"
            )
        return out


def _read_file_window(path: Path, offset: int) -> str:
    """Return one window of a file, with a marker telling the model how to continue."""
    text = path.read_text(errors="replace")
    total = len(text)
    if offset < 0 or (offset and offset >= total):
        raise ValueError(f"offset {offset} is outside the file (length {total} characters)")
    end = min(offset + _MAX_TOOL_OUTPUT, total)
    if end < total:
        newline = text.rfind("\n", offset, end)
        if newline > offset + _MAX_TOOL_OUTPUT // 2:
            end = newline + 1
    chunk = text[offset:end]
    if end < total:
        chunk += f"\n[truncated: characters {offset}-{end} of {total}; call read_file with offset={end} to continue]"
    return chunk


def _parse_tool_args(fn: dict) -> tuple[dict, str | None]:
    """Parse tool-call arguments, returning (args, error).

    Unusable arguments are replaced by `{}` in the message itself, because servers re-parse the
    history on the next request and would reject it.
    """
    raw = fn.get("arguments")
    try:
        args = json.loads(raw or "{}") if isinstance(raw, str) else raw
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ValueError("expected a JSON object")
        return args, None
    except ValueError as exc:
        fn["arguments"] = "{}"
        return {}, (
            f"error: tool arguments were not valid JSON ({exc}); the call was not run. "
            "They may have been cut off by the output limit: resend the call with complete, shorter arguments."
        )


class ToolCache:
    """Session-scoped cache for file reads (mtime/size) and web lookups (TTL).

    git and swartch are never cached: the workspace can change outside the agent.
    """

    def __init__(self, ttl_s: float = 900.0):
        self._ttl_s = ttl_s
        self._fs_cache: dict[tuple[str, str, str], tuple[tuple[int, int], str]] = {}
        self._net_cache: dict[tuple[str, str], tuple[float, str]] = {}

    def execute(self, workdir: Path, name: str, args: dict, policy: str = "full") -> tuple[str, bool]:
        if name in ("read_file", "list_files"):
            rel = args.get("path", "." if name == "list_files" else "")
            try:
                target = safe_path(workdir, rel)
                st = target.stat()
                sig = (st.st_mtime_ns, st.st_size)
                key = (name, str(target), str(args.get("offset") or 0))
                hit = self._fs_cache.get(key)
                if hit is not None and hit[0] == sig:
                    return hit[1], True
            except Exception:
                key = None
                sig = None
            out = run_tool(workdir, name, args, policy=policy)
            if key is not None and sig is not None:
                self._fs_cache[key] = (sig, out)
            return out, False

        if name in ("web_search", "fetch_url"):
            norm = (
                f"{str(args.get('query', '')).strip().lower()}|{args.get('max_results', 5)}"
                if name == "web_search"
                else str(args.get("url", "")).strip()
            )
            key = (name, norm)
            now = time.monotonic()
            hit = self._net_cache.get(key)
            if hit is not None and (now - hit[0]) < self._ttl_s:
                return hit[1], True
            out = run_tool(workdir, name, args, policy=policy)
            self._net_cache[key] = (now, out)
            return out, False

        return run_tool(workdir, name, args, policy=policy), False


def run_tool(workdir: Path, name: str, args: dict, policy: str = "full") -> str:
    if name == "web_search":
        return _web_search(str(args.get("query", "")), args.get("max_results", 5))
    if name == "fetch_url":
        return _fetch_url(str(args.get("url", "")))
    if name == "swartch":
        raw_args = args.get("args", "")
        parts = shlex.split(raw_args) if isinstance(raw_args, str) else list(raw_args)
        if "--workspace" in parts and "--vocabulary" not in parts and _SWARTCH_VOCAB.is_file():
            parts = ["--vocabulary", str(_SWARTCH_VOCAB), *parts]
        bin_path = _find_tool_binary("swartch")
        argv, env = _SANDBOX.wrap([bin_path, *parts], workdir, name, readable=(_SWARTCH_VOCAB,))
        res = subprocess.run(argv, env=env, cwd=workdir, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        return _command_result(res)
    if name == "run_shell":
        cmd = args.get("command", "")
        return _run_shell(cmd, workdir, _DEFAULT_SHELL_TIMEOUT)
    if name in ("git", "gh"):
        raw_args = args.get("args", "")
        parts = shlex.split(raw_args) if isinstance(raw_args, str) else list(raw_args)
        if not parts:
            raise ValueError(f"{name} requires non-empty args")
        if policy == "read_only":
            if name == "git":
                if not _is_readonly_git(parts):
                    raise ValueError(f"git '{' '.join(parts)[:80]}' denied under read_only policy")
            else:
                non_flags = tuple(p for p in parts if not p.startswith("-"))
                if not any(non_flags[:len(pfx)] == pfx for pfx in _GH_READ_PREFIXES):
                    raise ValueError(f"gh '{' '.join(non_flags[:2])}' denied under read_only policy")
        bin_path = _find_tool_binary(name)
        argv, env = _SANDBOX.wrap([bin_path, *parts], workdir, name, read_only=policy == "read_only")
        res = subprocess.run(argv, env=env, cwd=workdir, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
        return _command_result(res)
    if name == "read_file":
        rf = safe_path(workdir, args["path"])
        if rf.is_dir():
            raise ValueError(f"'{args['path']}' is a directory; use list_files to see its contents")
        return _read_file_window(rf, int(args.get("offset") or 0))
    if name == "write_file":
        p = safe_path(workdir, args["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(args.get("content", ""), encoding="utf-8")
        return f"wrote {p.relative_to(workdir)}"
    if name == "edit_file":
        p = safe_path(workdir, args["path"])
        text = p.read_text(encoding="utf-8")
        old = args["old"]
        if not old:
            raise ValueError("'old' must not be empty")
        matches = text.count(old)
        if matches == 0:
            raise ValueError(f"target not found in {args['path']}")
        if matches > 1:
            raise ValueError(
                f"target matches {matches} places in {args['path']}; include more surrounding text so it is unique"
            )
        p.write_text(text.replace(old, args["new"], 1), encoding="utf-8")
        return f"edited {p.relative_to(workdir)}"
    if name == "list_files":
        rel = args.get("path", ".")
        root = safe_path(workdir, rel)
        entries = sorted(str(p.relative_to(workdir)) for p in root.iterdir())[:200]
        return "\n".join(entries) or "(empty)"
    return f"unknown tool: {name}"


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command in the workspace. It runs in a sandbox: your files outside the workspace are not visible, only the workspace keeps changes, and background processes end with the command. The exit code is checked for you, so do not add echo $?. Output starting with '(exit N) COMMAND FAILED' means it failed; '(stopped: ...)' means it was killed; otherwise it succeeded. Long output is shortened in the middle.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file inside the workspace. Long files are returned in parts: pass the offset given in the truncation note to continue.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace a unique target string inside a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                },
                "required": ["path", "old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List entries in a directory inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git",
            "description": "Run a git command inside the workspace (e.g. args='status -s' or 'diff').",
            "parameters": {
                "type": "object",
                "properties": {"args": {"type": "string"}},
                "required": ["args"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gh",
            "description": "Run a GitHub CLI (gh) command inside the workspace (e.g. args='issue list' or 'pr view 12').",
            "parameters": {
                "type": "object",
                "properties": {"args": {"type": "string"}},
                "required": ["args"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web and return titles, URLs, and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch an exact http/https URL (from web_search results or the user; never guess URLs) and return readable plain text (max 8000 chars).",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "swartch",
            "description": "Run the swartch architecture audit CLI inside the workspace. For an audit pass args='--workspace .' (the vocabulary file is added automatically); use args='--help' for usage.",
            "parameters": {
                "type": "object",
                "properties": {"args": {"type": "string"}},
            },
        },
    },
]


TOOL_POLICIES: dict[str, list[str]] = {
    k: list(v)
    for k, v in _POLICY_CFG.get(
        "policies",
        {
            "none": [],
            "read_only": ["read_file", "list_files", "git", "gh", "swartch", "web_search", "fetch_url"],
            "read_write": ["read_file", "write_file", "edit_file", "list_files", "git", "gh", "swartch", "web_search", "fetch_url"],
            "full": ["read_file", "write_file", "edit_file", "list_files", "git", "gh", "swartch", "web_search", "fetch_url", "run_shell"],
        },
    ).items()
}


def tools_for_policy(policy: str) -> list[dict]:
    allowed = set(TOOL_POLICIES.get(policy, []))
    return [t for t in TOOLS if t.get("function", {}).get("name") in allowed]


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_think(text: str) -> str:
    """Remove model reasoning from visible/history text.

    Handles complete `<think>...</think>` blocks, a lone closing `</think>` (the opening tag is
    injected by the chat template, so everything before it is reasoning), and an unterminated
    `<think>` (output cut off at max_tokens).
    """
    if not text:
        return text
    out = _THINK_BLOCK_RE.sub("", text)
    low = out.lower()
    if "</think>" in low:
        out = out[low.rfind("</think>") + len("</think>"):]
        low = out.lower()
    if "<think>" in low:
        out = out[: low.find("<think>")]
    return out.strip()


def chat_with_tools(
    url: str,
    model: str,
    messages: list,
    max_tokens: int,
    timeout: int,
    tools: list[dict] | None = None,
    on_delta=None,
    cancel_ev: threading.Event | None = None,
    no_tools: bool = False,
    tool_choice: str | dict | None = None,
) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "tools": TOOLS if tools is None else tools,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if no_tools:
        body.pop("tools", None)
    elif tool_choice is not None:
        body["tool_choice"] = tool_choice
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=_http_timeout(timeout)) as r:
        ctype = (r.headers.get("Content-Type") or "").lower()
        if "application/json" in ctype:
            msg = json.load(r)["choices"][0]["message"]
            clean = strip_think(msg.get("content") or "")
            msg["content"] = clean
            if on_delta and clean:
                on_delta(clean)
            return msg

        content_parts: list[str] = []
        tc_acc: dict[int, dict] = {}
        for raw_line in r:
            if cancel_ev is not None and cancel_ev.is_set():
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            data = json.loads(payload)
            choice = (data.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            text = delta.get("content")
            if text:
                content_parts.append(text)
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                entry = tc_acc.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    entry["id"] = tc["id"]
                if tc.get("type"):
                    entry["type"] = tc["type"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    entry["function"]["arguments"] += fn["arguments"]

        clean_content = strip_think("".join(content_parts))
        if on_delta and clean_content:
            on_delta(clean_content)
        msg: dict = {"role": "assistant", "content": clean_content}
        if tc_acc:
            msg["tool_calls"] = [tc_acc[i] for i in sorted(tc_acc)]
        return msg


_DEFERRED_INTENT_RE = re.compile(
    r"\b(let me|i['’]ll|i will|i['’]m going to|trying|fetching|checking)\b",
    re.IGNORECASE,
)


def run_tool_turn(url: str, model: str, workdir: Path, messages: list, user_text: str, max_tokens: int, timeout: int, quiet: bool = False, tool_cache: ToolCache | None = None, session_log: SessionLog | None = None, approve=None) -> tuple[str, float]:
    """Run one user request to completion. `approve(name, args)` decides destructive calls; None refuses them."""
    log = session_log if session_log is not None else SessionLog(None)
    messages.append({"role": "user", "content": user_text})
    t0 = time.time()
    cache = tool_cache if tool_cache is not None else ToolCache()
    last_round_had_error = False
    nudged_after_error = False
    retried_empty = False
    force_tool_next = False
    bad_arg_rounds = 0
    guard = LoopGuard()
    claims = FailureClaimGuard()
    while True:
        started = False
        sp = None if quiet else Spinner("thinking")
        if sp is not None:
            sp.__enter__()

        def _on_delta(tok: str):
            nonlocal started
            if quiet:
                return
            if not started:
                if sp is not None:
                    sp.stop()
                print(f"\n{GREEN}{BOLD}agent>{RESET} ", end="", flush=True)
                started = True
            print(tok, end="", flush=True)

        try:
            msg = chat_with_tools(
                url,
                model,
                messages,
                max_tokens,
                timeout,
                on_delta=_on_delta,
                tool_choice="required" if force_tool_next else None,
            )
        finally:
            if sp is not None:
                sp.stop()
        force_tool_next = False
        if not quiet and started:
            print()

        messages.append(msg)
        tcs = msg.get("tool_calls") or []
        if not tcs:
            content = (msg.get("content") or "").strip()
            if not content and not retried_empty:
                retried_empty = True
                messages.pop()  # drop empty assistant message
                summary_msgs = _flatten_tool_history(messages) + [
                    {
                        "role": "user",
                        "content": "Provide your final answer directly and concisely now.",
                    }
                ]
                sp2 = None if quiet else Spinner("summarizing")
                if sp2 is not None:
                    sp2.__enter__()
                try:
                    msg = chat_with_tools(
                        url,
                        model,
                        summary_msgs,
                        max_tokens,
                        timeout,
                        on_delta=_on_delta,
                        no_tools=True,
                    )
                finally:
                    if sp2 is not None:
                        sp2.stop()
                if not quiet and started:
                    print()
                messages.append(msg)
                content = (msg.get("content") or "").strip()
            if (
                last_round_had_error
                and not nudged_after_error
                and content
                and len(content) < 280
                and _DEFERRED_INTENT_RE.search(content)
            ):
                nudged_after_error = True
                force_tool_next = True
                messages.append({
                    "role": "user",
                    "content": "Execute that tool call now instead of narrating it.",
                })
                continue
            fix = claims.correction(content)
            if fix:
                log.event("corrected", text=content)
                if not quiet:
                    print(f"  {YELLOW}[correcting]{RESET} the answer claims success, but the last command failed")
                messages.append({"role": "user", "content": fix})
                continue
            elapsed = time.time() - t0
            if not quiet:
                if not started:
                    print(f"\n{GREEN}{BOLD}agent>{RESET} {content or '(empty response from model)'}")
                print(f"  {DIM}[{elapsed:.1f}s]{RESET}")
            return content, elapsed
        last_round_had_error = False
        round_had_bad_args = False
        for tc in tcs:
            fn = tc.get("function", {})
            name = fn.get("name", "")
            args, arg_error = _parse_tool_args(fn)
            action = _format_tool_action(name, args)
            refused = not arg_error and _needs_approval(name, args) and not (approve is not None and approve(name, args))
            tsp = None if quiet else Spinner(action)
            if tsp is not None:
                tsp.__enter__()
            from_cache = False
            call_id = tc.get("id") or "call_0"
            log.tool_call(call_id, name, args)
            call_t0 = time.monotonic()
            try:
                if arg_error:
                    out = arg_error
                    last_round_had_error = round_had_bad_args = True
                elif refused:
                    out = _NOT_APPROVED
                else:
                    out, from_cache = cache.execute(workdir, name, args, policy="full")
            except Exception as e:
                out = f"error: {e}"
                last_round_had_error = True
            finally:
                if tsp is not None:
                    tsp.stop()
            log.tool_result(call_id, name, out, time.monotonic() - call_t0, cached=from_cache)
            claims.observe(name, out)
            if not quiet:
                preview = out.splitlines()[0][:100] if out else "(ok)"
                tag = f"{CYAN}[cached]{RESET}" if from_cache else f"{YELLOW}[doing]{RESET}"
                print(f"  {tag} {action} {DIM}-> {preview}{RESET}")
            messages.append({
                "role": "tool",
                "tool_call_id": tc.get("id", "call_0"),
                "name": name,
                "content": guard.observe(name, args, out),
            })
        bad_arg_rounds = bad_arg_rounds + 1 if round_had_bad_args else 0
        if bad_arg_rounds >= _MAX_BAD_ARG_ROUNDS:
            raise RuntimeError(f"model sent invalid tool arguments {bad_arg_rounds} rounds in a row; try a higher --max-tokens")
        out_of_time = _DEFAULT_TURN_TIMEOUT > 0 and time.time() - t0 > _DEFAULT_TURN_TIMEOUT
        if guard.should_stop or out_of_time:
            why = (
                f"this request passed its {_DEFAULT_TURN_TIMEOUT:g}s time limit"
                if out_of_time else "you are repeating tool calls without progress"
            )
            log.event("stopped", text=why)
            if not quiet:
                print(f"  {YELLOW}[stopped]{RESET} {why.replace('you are', 'the agent is')}")
            final = chat_with_tools(
                url,
                model,
                _flatten_tool_history(messages) + [{
                    "role": "user",
                    "content": (
                        f"Stop: {why}. Do not call more tools. "
                        "State what you completed, what you verified, and what is still unresolved."
                    ),
                }],
                max_tokens,
                timeout,
                no_tools=True,
            )
            content = (final.get("content") or "").strip() or f"Stopped: {why.replace('you are', 'the agent was')}; the task is not complete."
            messages.append({"role": "assistant", "content": content})
            elapsed = time.time() - t0
            if not quiet:
                print(f"\n{GREEN}{BOLD}agent>{RESET} {content}\n  {DIM}[{elapsed:.1f}s]{RESET}")
            return content, elapsed


def run_bench(suite: str, backends: list[str], urls: dict[str, str], model: str, formats: list[str], prompts: list[str], workdir: Path, max_tokens: int, timeout: int):
    prompts = prompts or (DEFAULT_TOOL_PROMPTS if suite == "tool_call" else DEFAULT_ESSAY_PROMPTS)
    total_steps = len(backends) * len(prompts)
    done = 0
    results = []
    t_suite = time.time()

    render_progress(0, total_steps, "starting", 0.0)
    for b in backends:
        url = urls[b]
        msgs: list = []
        warmup_s = 0.0
        note = ""
        status = "ok"
        try:
            warmup_s = warmup_endpoint(url, model, timeout=timeout, quiet=True)
        except Exception as e:
            status = "error"
            note = f"warmup: {format_request_error(e)}"
        b_t0 = time.time()
        ok_count = 0
        per_prompt = []
        for idx, p in enumerate(prompts, 1):
            render_progress(done, total_steps, f"{b} prompt {idx}/{len(prompts)}", time.time() - t_suite)
            try:
                if suite == "tool_call":
                    _, dt = run_tool_turn(url, model, workdir, msgs, p, max_tokens, timeout, quiet=True)
                else:
                    _, dt = run_essay_turn(url, model, msgs, p, max_tokens, timeout, quiet=True)
                ok_count += 1
                per_prompt.append(round(dt, 2))
            except Exception as e:
                status = "error"
                note = format_request_error(e)
            done += 1
            render_progress(done, total_steps, f"{b} prompt {idx}/{len(prompts)}", time.time() - t_suite)
        results.append({
            "backend": b,
            "url": url,
            "model": model,
            "status": status,
            "total_s": round(time.time() - b_t0, 2),
            "prompts_ok": ok_count,
            "prompts_total": len(prompts),
            "per_prompt_s": per_prompt,
            "warmup_s": round(warmup_s, 2),
            "note": note or f"warmup={warmup_s:.2f}s per_prompt={per_prompt}",
        })
    emit_reports(results, formats, suite, model)


def _stream_to_queue(url: str, model: str, messages: list, max_tokens: int, timeout: int, ev_q: queue.Queue, side: str, cancel_ev: threading.Event | None = None):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": True}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    chunks = []
    try:
        with urllib.request.urlopen(req, timeout=_http_timeout(timeout)) as r:
            for raw_line in r:
                if cancel_ev is not None and cancel_ev.is_set():
                    ev_q.put(("cancelled", side, "".join(chunks), time.time() - t0))
                    return
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                data = json.loads(payload)
                delta = data.get("choices", [{}])[0].get("delta", {}).get("content")
                if delta:
                    chunks.append(delta)
        final_text = strip_think("".join(chunks))
        if final_text:
            ev_q.put(("delta", side, final_text))
        ev_q.put(("done", side, final_text, time.time() - t0))
    except Exception as exc:
        ev_q.put(("error", side, format_request_error(exc)))


def _with_report_reminder(messages: list) -> list:
    """Return a copy of `messages` whose last user turn carries the report-format reminder.

    The reminder is added to a copy only, so it is never stored in the conversation history.
    """
    reminder = str(_POLICY_CFG.get("roles", {}).get("common", {}).get("report_reminder", "")).strip()
    if not reminder or not messages or messages[-1].get("role") != "user":
        return messages
    out = list(messages)
    last = dict(out[-1])
    last["content"] = f"{last.get('content', '')}\n\n{reminder}"
    out[-1] = last
    return out


def _flatten_tool_history(messages: list) -> list:
    """Copy `messages` with tool calls/results rewritten as plain text.

    Used for the final `no_tools=True` summary turn so chat templates do not
    re-inject `<tool_call>` / `<tool_response>` XML that primes another call.
    """
    out: list[dict] = []
    for m in messages:
        role = m.get("role", "")
        if role == "assistant" and m.get("tool_calls"):
            parts = []
            text = (m.get("content") or "").strip()
            if text:
                parts.append(text)
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                parts.append(f"[called {fn.get('name', 'tool')}({fn.get('arguments', '')})]")
            out.append({"role": "assistant", "content": "\n".join(parts)})
        elif role == "tool":
            label = m.get("name") or m.get("tool_call_id") or "tool"
            content = (m.get("content") or "").strip()
            out.append({"role": "user", "content": f"[result from {label}]\n{content}"})
        else:
            out.append(dict(m))
    return out


def _agent_worker(agent: dict, messages: list, max_tokens: int, timeout: int, ev_q: queue.Queue, side: str, cancel_ev: threading.Event | None = None):
    log = agent.get("session_log") or SessionLog(None)
    who = agent.get("name", side)
    log.event("prompt", agent=who, text=messages[-1].get("content") or "")
    ev_q = LoggedEvents(ev_q, log, who)
    messages = _with_report_reminder(messages)
    policy = agent.get("tool_policy", "none")
    allowed = set(TOOL_POLICIES.get(policy, []))
    if not allowed:
        _stream_to_queue(agent["url"], agent["model"], messages, max_tokens, timeout, ev_q, side, cancel_ev=cancel_ev)
        return

    tool_defs = tools_for_policy(policy)
    workdir = Path(agent["workdir"])
    t0 = time.time()
    work_msgs = list(messages)
    tool_calls_run = 0
    claims = FailureClaimGuard()
    try:
        for _ in range(_TEAM_MAX_ROUNDS):
            if cancel_ev is not None and cancel_ev.is_set():
                ev_q.put(("cancelled", side, "", time.time() - t0))
                return
            streamed_any = False

            def _team_delta(tok: str):
                nonlocal streamed_any
                streamed_any = True
                ev_q.put(("delta", side, tok))

            msg = chat_with_tools(
                agent["url"],
                agent["model"],
                work_msgs,
                max_tokens,
                timeout,
                tools=tool_defs,
                on_delta=_team_delta,
                cancel_ev=cancel_ev,
            )
            if cancel_ev is not None and cancel_ev.is_set():
                ev_q.put(("cancelled", side, "", time.time() - t0))
                return
            work_msgs.append(msg)
            tcs = msg.get("tool_calls") or []
            if not tcs:
                final_txt = (msg.get("content") or "").strip()
                if tool_calls_run and not final_txt:
                    ev_q.put((
                        "error",
                        side,
                        f"model returned empty final response after {tool_calls_run} tool call(s)",
                    ))
                    return
                fix = claims.correction(final_txt)
                if fix:
                    log.event("corrected", agent=who, text=final_txt)
                    ev_q.put(("delta", side, "\n  [correcting] the answer claims success, but the last command failed\n"))
                    work_msgs.append({"role": "user", "content": fix})
                    continue
                if final_txt and not streamed_any:
                    ev_q.put(("delta", side, final_txt))
                ev_q.put(("done", side, final_txt, time.time() - t0, work_msgs[len(messages):]))
                return
            for tc in tcs:
                if cancel_ev is not None and cancel_ev.is_set():
                    ev_q.put(("cancelled", side, "", time.time() - t0))
                    return
                fn = tc.get("function", {})
                name = fn.get("name", "")
                tc_args, arg_error = _parse_tool_args(fn)
                action = _format_tool_action(name, tc_args)
                ev_q.put(("delta", side, f"\n  [doing] {action}\n"))
                call_id = tc.get("id") or "call_0"
                log.tool_call(call_id, name, tc_args, agent=who)
                call_t0 = time.monotonic()
                if name not in allowed:
                    out = f"error: tool '{name}' denied by policy '{policy}'"
                elif arg_error:
                    out = arg_error
                elif _needs_approval(name, tc_args):
                    out = _NOT_APPROVED  # the split-screen view has no approval prompt
                else:
                    try:
                        out = run_tool(workdir, name, tc_args, policy=policy)
                    except Exception as exc:
                        out = f"error: {exc}"
                log.tool_result(call_id, name, out, time.monotonic() - call_t0, agent=who)
                claims.observe(name, out)
                preview = out.splitlines()[0][:100] if out else "(ok)"
                ev_q.put(("delta", side, f"  -> {preview}\n"))
                tool_calls_run += 1
                work_msgs.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", "call_0"),
                    "name": name,
                    "content": out,
                })
        wrap_msgs = _flatten_tool_history(work_msgs) + [{
            "role": "user",
            "content": (
                "You have used all available tool rounds. Do NOT call any more tools or emit <tool_call> tags. "
                "Answer now from what you already learned above, ending with exactly these three lines: "
                "`Done: ...`, `Verified: ...`, `Blocked: ...`."
            ),
        }]
        final_msg = chat_with_tools(
            agent["url"], agent["model"], wrap_msgs, max_tokens, timeout,
            on_delta=None, cancel_ev=cancel_ev, no_tools=True,
        )
        if cancel_ev is not None and cancel_ev.is_set():
            ev_q.put(("cancelled", side, "", time.time() - t0))
            return
        summary = (final_msg.get("content") or "").strip()
        if "<tool_call>" in summary or "</tool_call>" in summary:
            ev_q.put((
                "error",
                side,
                "model emitted a tool call after tool rounds were exhausted",
            ))
            return
        if not summary:
            ev_q.put((
                "error",
                side,
                f"model returned empty summary after exhausting {_TEAM_MAX_ROUNDS} tool rounds",
            ))
            return
        work_msgs.append({"role": "assistant", "content": summary})
        ev_q.put(("delta", side, "\n" + summary))
        ev_q.put(("done", side, summary, time.time() - t0, work_msgs[len(messages):]))
    except Exception as exc:
        ev_q.put(("error", side, format_request_error(exc)))


def _common_rules() -> str:
    return str(_POLICY_CFG.get("roles", {}).get("common", {}).get("rules", "")).strip()


def _role_persona(role_name: str) -> str:
    persona = _role_persona_base(role_name)
    common = _common_rules()
    return f"{persona}\n\n{common}" if common else persona


def _role_persona_base(role_name: str) -> str:
    roles = _POLICY_CFG.get("roles", {})
    norm = role_name.strip().lower().replace(" ", "_")
    for key, cfg in roles.items():
        if key in ("pm", "common") or not isinstance(cfg, dict):
            continue
        cfg_name = str(cfg.get("name", "")).strip().lower().replace(" ", "_")
        if norm in (key.lower(), cfg_name) or (key == "architect" and "arch" in norm) or (key == "senior_engineer" and ("senior" in norm or "eng" in norm)):
            p = str(cfg.get("persona", "")).strip()
            if p:
                return p
    meta = _POLICY_CFG.get("meta", {})
    org = meta.get("org", "SWE Labs")
    rust_v = meta.get("rust_version", "1.100.1")
    arch = meta.get("architecture", "SWE Architecture 4.0 (swarch)")
    return (
        f"You are {role_name} on the {org} engineering team, reporting to the {_PM_NAME}. "
        f"Core stack: Rust {rust_v} + {arch}. Deliver production-grade code with zero stubs, hacks, or workarounds."
    )


def _team_system_prompt(agent: dict, peer: dict, peer_side: str) -> str:
    allowed = TOOL_POLICIES.get(agent.get("tool_policy", "none"), [])
    tools_desc = ", ".join(allowed) if allowed else "none (chat only)"
    persona = _role_persona(agent["name"])
    return (
        f"{persona}\n\n"
        f"You are speaking directly with the user ({_PM_NAME}). "
        f"Your peer is {peer['name']} (@{peer['name']} or @{peer_side}).\n"
        f"Workspace root: {agent['workdir']}\n"
        f"Allowed tools: {tools_desc}\n"
        "Rules:\n"
        f"1. Reply directly and concisely to the {_PM_NAME}.\n"
        "2. Use your allowed tools when inspection, web research, swartch audits, git/gh, or edits are requested.\n"
        f"3. Do NOT message {peer['name']} unless the {_PM_NAME} asked you to delegate/hand off to them. "
        f"When delegating to {peer['name']}, include @{peer['name']} (or @{peer_side}) with your request."
    )


def _parse_admin_target(text: str, agent_a: dict, agent_b: dict) -> tuple[str | None, str]:
    """Parse explicit @A / @B / @<Role> / @all prefix; returns ('A'|'B'|'ALL'|None, body)."""
    if not text.startswith("@"):
        return (None, text)
    head, _, rest = text[1:].partition(" ")
    h = head.strip().lower()
    body = rest.strip()
    if h in ("all", "both", "team"):
        return ("ALL", body or text)
    if h in ("a", "left", agent_a["name"].lower()):
        return ("A", body or text)
    if h in ("b", "right", agent_b["name"].lower()):
        return ("B", body or text)
    return (None, text)


def _extract_peer_handoff(reply_text: str, peer: dict, peer_side: str) -> str | None:
    """Return delegated message if reply explicitly @mentions peer outside <think> tags."""
    import re
    cleaned = re.sub(r"<think>.*?</think>", "", reply_text, flags=re.DOTALL).strip()
    if not cleaned:
        return None
    pattern = rf"(?i)(?:^|\s)(@(?:{re.escape(peer['name'])}|{peer_side})\b.*)"
    m = re.search(pattern, cleaned, flags=re.DOTALL)
    return m.group(1).strip() if m else None


def _wrap_pane_lines(raw_text: str, width: int) -> list[str]:
    w = max(8, width)
    out: list[str] = []
    for para in raw_text.splitlines() or [""]:
        wrapped = textwrap.wrap(para, width=w, replace_whitespace=False, drop_whitespace=False)
        out.extend(wrapped or [""])
    return out


def run_team_split_screen(team_style: str, agent_a: dict, agent_b: dict, max_tokens: int, timeout: int):
    import curses

    def _ui(stdscr):
        curses.curs_set(1)
        stdscr.nodelay(True)
        stdscr.keypad(True)
        try:
            curses.start_color()
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_CYAN, -1)
            curses.init_pair(2, curses.COLOR_GREEN, -1)
            curses.init_pair(3, curses.COLOR_YELLOW, -1)
            curses.init_pair(4, curses.COLOR_RED, -1)
        except Exception:
            pass

        buf_a = ""
        buf_b = ""
        hist_a: list[dict] = [{"role": "system", "content": _team_system_prompt(agent_a, agent_b, "B")}]
        hist_b: list[dict] = [{"role": "system", "content": _team_system_prompt(agent_b, agent_a, "A")}]
        input_buf = ""
        status_msg = f"ready — tag @{agent_a['name']}, @{agent_b['name']}, or @all"
        ev_q: queue.Queue = queue.Queue()
        busy = False
        spin_a_t0: float | None = None
        spin_b_t0: float | None = None
        spin_frames = Spinner.FRAMES
        pending_admin_cmd: str | None = None
        active_side: str | None = None
        mention_open = False
        mention_idx = 0
        scroll_a = 0
        scroll_b = 0
        last_max_a = 0
        last_max_b = 0
        last_body_h = 10

        def _adjust_scroll(delta: int, absolute: str | None = None):
            nonlocal scroll_a, scroll_b
            move_a = active_side in (None, "A")
            move_b = active_side in (None, "B")
            if move_a:
                if absolute == "top":
                    scroll_a = last_max_a
                elif absolute == "bottom":
                    scroll_a = 0
                else:
                    scroll_a = max(0, min(last_max_a, scroll_a + delta))
            if move_b:
                if absolute == "top":
                    scroll_b = last_max_b
                elif absolute == "bottom":
                    scroll_b = 0
                else:
                    scroll_b = max(0, min(last_max_b, scroll_b + delta))

        def _mention_candidates() -> list[tuple[str, str]]:
            all_opts = [
                (f"@{agent_a['name']}", f"A [{agent_a.get('tool_policy', 'none')} | {agent_a['backend']}]"),
                (f"@{agent_b['name']}", f"B [{agent_b.get('tool_policy', 'none')} | {agent_b['backend']}]"),
                ("@all", "send to both agents in parallel"),
            ]
            tok = input_buf.rsplit(" ", 1)[-1] if " " in input_buf else input_buf
            if tok.startswith("@"):
                q = tok[1:].lower()
                filtered = [(m, d) for m, d in all_opts if m[1:].lower().startswith(q)]
                return filtered or all_opts
            return all_opts

        def _pane_line_attr(line: str, is_left: bool) -> int:
            s = line.lstrip()
            if s.startswith((f"{_PM_NAME} ->", "Admin ->", "[handoff ", "[stopped", "[error")):
                return (curses.color_pair(3 if is_left else 1)) | curses.A_BOLD
            if s.startswith(("[tool:", "[doing]", "-> ")):
                return curses.color_pair(3)
            if s.startswith("[") and f"{agent_a['name'] if is_left else agent_b['name']}>" in s:
                return (curses.color_pair(1 if is_left else 2)) | curses.A_BOLD
            return curses.color_pair(1 if is_left else 2)

        def _render():
            nonlocal scroll_a, scroll_b, last_max_a, last_max_b, last_body_h
            stdscr.erase()
            rows, cols = stdscr.getmaxyx()
            if rows < 8 or cols < 28:
                stdscr.addnstr(0, 0, "Terminal too small for split-screen (need >=8x28)", cols - 1)
                stdscr.refresh()
                return
            mid = cols // 2
            left_w = max(8, mid - 1)
            right_w = max(8, cols - mid - 2)
            body_h = rows - 4

            top = f" microinfer team | {team_style} | {status_msg}"
            stdscr.addnstr(0, 0, top.ljust(cols - 1), cols - 1, curses.A_REVERSE)

            hdr_a = f" @{agent_a['name']} [{agent_a.get('tool_policy', 'none')} | {agent_a['backend']}]"
            hdr_b = f" @{agent_b['name']} [{agent_b.get('tool_policy', 'none')} | {agent_b['backend']}]"
            stdscr.addnstr(1, 0, hdr_a, left_w, curses.color_pair(1) | curses.A_BOLD)
            stdscr.addnstr(1, mid, "|", 1, curses.A_DIM)
            stdscr.addnstr(1, mid + 1, hdr_b, right_w, curses.color_pair(2) | curses.A_BOLD)

            now = time.time()
            view_a = buf_a
            if spin_a_t0 is not None:
                dt_a = now - spin_a_t0
                ch_a = spin_frames[int(dt_a * 10) % len(spin_frames)]
                view_a += f"{ch_a} thinking... {dt_a:.1f}s"
            view_b = buf_b
            if spin_b_t0 is not None:
                dt_b = now - spin_b_t0
                ch_b = spin_frames[int(dt_b * 10) % len(spin_frames)]
                view_b += f"{ch_b} thinking... {dt_b:.1f}s"

            all_a = _wrap_pane_lines(view_a, left_w)
            all_b = _wrap_pane_lines(view_b, right_w)
            last_body_h = body_h
            last_max_a = max(0, len(all_a) - body_h)
            last_max_b = max(0, len(all_b) - body_h)
            scroll_a = max(0, min(scroll_a, last_max_a))
            scroll_b = max(0, min(scroll_b, last_max_b))
            end_a = len(all_a) - scroll_a
            end_b = len(all_b) - scroll_b
            lines_a = all_a[max(0, end_a - body_h):end_a]
            lines_b = all_b[max(0, end_b - body_h):end_b]
            if scroll_a > 0:
                sa_tag = f" ↑{scroll_a}/{last_max_a} "
                if len(sa_tag) < left_w:
                    stdscr.addnstr(1, left_w - len(sa_tag), sa_tag, len(sa_tag), curses.color_pair(3) | curses.A_BOLD)
            if scroll_b > 0:
                sb_tag = f" ↑{scroll_b}/{last_max_b} "
                if len(sb_tag) < right_w:
                    stdscr.addnstr(1, mid + 1 + right_w - len(sb_tag), sb_tag, len(sb_tag), curses.color_pair(3) | curses.A_BOLD)
            for r in range(body_h):
                y = 2 + r
                if r < len(lines_a):
                    stdscr.addnstr(y, 0, lines_a[r], left_w, _pane_line_attr(lines_a[r], True))
                stdscr.addnstr(y, mid, "|", 1, curses.A_DIM)
                if r < len(lines_b):
                    stdscr.addnstr(y, mid + 1, lines_b[r], right_w, _pane_line_attr(lines_b[r], False))

            # Legends right-aligned on row above Admin textfield
            legend_items = [
                (f"@{agent_a['name']}", curses.color_pair(1) | curses.A_BOLD),
                (f"@{agent_b['name']}", curses.color_pair(2) | curses.A_BOLD),
                ("@all", curses.color_pair(3) | curses.A_BOLD),
                ("Esc stop", curses.color_pair(3)),
                ("PgUp/Dn", curses.A_DIM),
                ("/bye", curses.A_DIM),
                ("/clear", curses.A_DIM),
                ("/back", curses.A_DIM),
                ("/quit", curses.A_DIM),
            ]
            legend_plain = "  ".join(txt for txt, _ in legend_items)
            if len(legend_plain) >= cols - 2:
                legend_items = legend_items[:4]
                legend_plain = "  ".join(txt for txt, _ in legend_items)
            div_y = rows - 2
            stdscr.addnstr(div_y, 0, "-" * (cols - 1), cols - 1, curses.A_DIM)
            x = max(0, cols - 1 - len(legend_plain) - 1)
            if x > 0:
                stdscr.addnstr(div_y, x, " ", 1, curses.A_DIM)
                x += 1
            for idx, (txt, attr) in enumerate(legend_items):
                if x + len(txt) >= cols:
                    break
                stdscr.addnstr(div_y, x, txt, cols - 1 - x, attr)
                x += len(txt)
                if idx + 1 < len(legend_items) and x + 2 < cols:
                    stdscr.addnstr(div_y, x, "  ", 2, curses.A_DIM)
                    x += 2

            if busy:
                t_ref = spin_a_t0 or spin_b_t0 or now
                dt_s = now - t_ref
                sp_ch = spin_frames[int(dt_s * 10) % len(spin_frames)]
                prompt_str = f"{_PM_LABEL} (Esc stop | {sp_ch} {dt_s:.1f}s)> "
            elif active_side == "A":
                prompt_str = f"{_PM_LABEL} (@{agent_a['name']})> "
            elif active_side == "B":
                prompt_str = f"{_PM_LABEL} (@{agent_b['name']})> "
            else:
                prompt_str = f"{_PM_LABEL}> "
            if mention_open and not busy:
                cands = _mention_candidates()
                sel_i = min(mention_idx, max(0, len(cands) - 1))
                base_y = max(2, rows - 2 - len(cands))
                for idx, (m_txt, m_desc) in enumerate(cands):
                    y = base_y + idx
                    if y >= rows - 2:
                        break
                    prefix = " > " if idx == sel_i else "   "
                    line_s = f"{prefix}{m_txt:<16} {m_desc}".ljust(cols - 1)
                    attr = (curses.color_pair(3) | curses.A_REVERSE | curses.A_BOLD) if idx == sel_i else curses.color_pair(1)
                    stdscr.addnstr(y, 0, line_s, cols - 1, attr)
            shown_in = input_buf[-(max(1, cols - len(prompt_str) - 2)):]
            stdscr.addnstr(rows - 1, 0, prompt_str + shown_in, cols - 1, curses.color_pair(3) | curses.A_BOLD)
            stdscr.move(rows - 1, min(cols - 1, len(prompt_str) + len(shown_in)))
            stdscr.refresh()

        def _read_key() -> int:
            ch = stdscr.getch()
            if ch != 27:
                return ch
            # Peek briefly to distinguish bare Esc from CSI/SS3 escape sequences
            # that ncurses leaves undecoded in xterm-256color application mode.
            buf = []
            deadline = time.time() + 0.04
            while time.time() < deadline:
                nx = stdscr.getch()
                if nx == -1:
                    time.sleep(0.005)
                    continue
                buf.append(nx)
                if nx in (65, 66, 67, 68, 70, 72, 126):  # A B C D F H ~
                    break
                if len(buf) >= 5:
                    break
            if not buf:
                return 27
            if len(buf) == 2 and buf[0] in (91, 79):  # '[' or 'O'
                code = buf[1]
                if code == 65:
                    return curses.KEY_UP
                if code == 66:
                    return curses.KEY_DOWN
                if code == 67:
                    return curses.KEY_RIGHT
                if code == 68:
                    return curses.KEY_LEFT
                if code == 72:
                    return curses.KEY_HOME
                if code == 70:
                    return curses.KEY_END
            if buf == [91, 49, 126]:  # [1~
                return curses.KEY_HOME
            if buf == [91, 52, 126]:  # [4~
                return curses.KEY_END
            if buf == [91, 53, 126]:  # [5~
                return curses.KEY_PPAGE
            if buf == [91, 54, 126]:  # [6~
                return curses.KEY_NPAGE
            return -1

        def _poll_live_admin(cancel_ev: threading.Event) -> str | None:
            nonlocal input_buf
            while True:
                ch = _read_key()
                if ch == -1:
                    return None
                if ch == 3:
                    cancel_ev.set()
                    raise KeyboardInterrupt
                if ch == 27:
                    cancel_ev.set()
                    return "/stop"
                if ch in (curses.KEY_PPAGE,):
                    _adjust_scroll(max(1, last_body_h - 2))
                    _render()
                    continue
                if ch in (curses.KEY_NPAGE,):
                    _adjust_scroll(-max(1, last_body_h - 2))
                    _render()
                    continue
                if ch == curses.KEY_UP:
                    _adjust_scroll(1)
                    _render()
                    continue
                if ch == curses.KEY_DOWN:
                    _adjust_scroll(-1)
                    _render()
                    continue
                if ch == curses.KEY_HOME:
                    _adjust_scroll(0, absolute="top")
                    _render()
                    continue
                if ch == curses.KEY_END:
                    _adjust_scroll(0, absolute="bottom")
                    _render()
                    continue
                if ch in (10, 13):
                    cmd = input_buf.strip()
                    input_buf = ""
                    if cmd:
                        cancel_ev.set()
                        return cmd
                elif ch in (curses.KEY_BACKSPACE, 127, 8):
                    input_buf = input_buf[:-1]
                elif 32 <= ch <= 126:
                    input_buf += chr(ch)

        def _drive_single_agent(side: str, user_msg: str, label: str, cancel_ev: threading.Event) -> tuple[str, str]:
            nonlocal buf_a, buf_b, status_msg, spin_a_t0, spin_b_t0, pending_admin_cmd
            agent = agent_a if side == "A" else agent_b
            hist = hist_a if side == "A" else hist_b
            hist.append({"role": "user", "content": user_msg})
            if side == "A":
                buf_a += label
                spin_a_t0 = time.time()
            else:
                buf_b += label
                spin_b_t0 = time.time()
            threading.Thread(
                target=_agent_worker,
                args=(agent, list(hist), max_tokens, timeout, ev_q, side, cancel_ev),
                daemon=True,
            ).start()
            while True:
                live_cmd = _poll_live_admin(cancel_ev)
                if live_cmd is not None:
                    spin_a_t0 = None
                    spin_b_t0 = None
                    if side == "A":
                        buf_a += f"\n[stopped by {_PM_NAME}]\n"
                    else:
                        buf_b += f"\n[stopped by {_PM_NAME}]\n"
                    if live_cmd != "/stop":
                        pending_admin_cmd = live_cmd
                    _render()
                    return ("stopped", "")
                try:
                    ev = ev_q.get(timeout=0.06)
                except queue.Empty:
                    _render()
                    continue
                if ev[0] == "delta":
                    if ev[1] != side:
                        continue
                    if side == "A":
                        spin_a_t0 = None
                        buf_a += ev[2]
                    else:
                        spin_b_t0 = None
                        buf_b += ev[2]
                elif ev[0] == "cancelled":
                    spin_a_t0 = None
                    spin_b_t0 = None
                    _render()
                    return ("stopped", "")
                elif ev[0] == "done":
                    if ev[1] != side:
                        continue
                    reply, dt = ev[2], ev[3]
                    extra_msgs = ev[4] if len(ev) > 4 else [{"role": "assistant", "content": reply}]
                    if extra_msgs:
                        hist.extend(extra_msgs)
                    else:
                        hist.append({"role": "assistant", "content": reply})
                    if side == "A":
                        spin_a_t0 = None
                        buf_a += f"\n[{dt:.1f}s]\n"
                    else:
                        spin_b_t0 = None
                        buf_b += f"\n[{dt:.1f}s]\n"
                    _render()
                    return ("ok", reply)
                elif ev[0] == "error":
                    if side == "A":
                        spin_a_t0 = None
                        buf_a += f"\n[error: {ev[2]}]\n"
                    else:
                        spin_b_t0 = None
                        buf_b += f"\n[error: {ev[2]}]\n"
                    status_msg = f"{agent['name']} error: {ev[2]}"
                    _render()
                    return ("error", ev[2])
                _render()

        def _run_exchange(raw_topic: str):
            nonlocal buf_a, buf_b, busy, status_msg, spin_a_t0, spin_b_t0, active_side, scroll_a, scroll_b
            target_side, topic = _parse_admin_target(raw_topic, agent_a, agent_b)
            if topic.strip().lower() == "/bye":
                if target_side == "ALL" or target_side is None:
                    if active_side is not None:
                        prev_name = agent_a["name"] if active_side == "A" else agent_b["name"]
                        if active_side == "A":
                            buf_a += f"\n[session ended by {_PM_NAME}]\n"
                        else:
                            buf_b += f"\n[session ended by {_PM_NAME}]\n"
                        active_side = None
                        status_msg = f"ended session with @{prev_name} — tag @{agent_a['name']}, @{agent_b['name']}, or @all"
                    else:
                        status_msg = f"no active session — tag @{agent_a['name']}, @{agent_b['name']}, or @all"
                elif target_side == "A":
                    buf_a += f"\n[session ended by {_PM_NAME}]\n"
                    if active_side == "A":
                        active_side = None
                    status_msg = f"ended session with @{agent_a['name']} — tag @{agent_a['name']}, @{agent_b['name']}, or @all"
                elif target_side == "B":
                    buf_b += f"\n[session ended by {_PM_NAME}]\n"
                    if active_side == "B":
                        active_side = None
                    status_msg = f"ended session with @{agent_b['name']} — tag @{agent_a['name']}, @{agent_b['name']}, or @all"
                _render()
                return
            if target_side is None:
                if active_side in ("A", "B"):
                    target_side = active_side
                else:
                    status_msg = f"missing @tag — use @{agent_a['name']}, @{agent_b['name']}, or @all"
                    _render()
                    return
            elif target_side == "ALL":
                active_side = None
            else:
                active_side = target_side
                if topic.strip().lower() == f"@{agent_a['name'].lower()}" or topic.strip().lower() == f"@{agent_b['name'].lower()}":
                    cur_name = agent_a["name"] if active_side == "A" else agent_b["name"]
                    status_msg = f"in session with @{cur_name} — type freely or /bye to exit"
                    _render()
                    return

            busy = True
            cancel_ev = threading.Event()
            while not ev_q.empty():
                try:
                    ev_q.get_nowait()
                except queue.Empty:
                    break

            if target_side == "ALL" or (team_style == "compare" and target_side == "ALL"):
                scroll_a = 0
                scroll_b = 0
                status_msg = "both agents working (Esc to stop)..."
                buf_a += f"\n{_PM_NAME} -> @{agent_a['name']}: {topic}\n{agent_a['name']}> "
                buf_b += f"\n{_PM_NAME} -> @{agent_b['name']}: {topic}\n{agent_b['name']}> "
                hist_a.append({"role": "user", "content": topic})
                hist_b.append({"role": "user", "content": topic})
                spin_a_t0 = time.time()
                spin_b_t0 = time.time()
                threading.Thread(target=_agent_worker, args=(agent_a, list(hist_a), max_tokens, timeout, ev_q, "A", cancel_ev), daemon=True).start()
                threading.Thread(target=_agent_worker, args=(agent_b, list(hist_b), max_tokens, timeout, ev_q, "B", cancel_ev), daemon=True).start()
                done_sides = set()
                while len(done_sides) < 2:
                    live_cmd = _poll_live_admin(cancel_ev)
                    if live_cmd is not None:
                        spin_a_t0 = None
                        spin_b_t0 = None
                        buf_a += f"\n[stopped by {_PM_NAME}]\n"
                        buf_b += f"\n[stopped by {_PM_NAME}]\n"
                        status_msg = f"stopped by {_PM_NAME}"
                        if live_cmd != "/stop":
                            nonlocal pending_admin_cmd
                            pending_admin_cmd = live_cmd
                        break
                    try:
                        ev = ev_q.get(timeout=0.06)
                    except queue.Empty:
                        _render()
                        continue
                    kind, side = ev[0], ev[1]
                    if kind == "delta":
                        if side == "A":
                            spin_a_t0 = None
                            buf_a += ev[2]
                        else:
                            spin_b_t0 = None
                            buf_b += ev[2]
                    elif kind == "done":
                        text, dt = ev[2], ev[3]
                        extra_msgs = ev[4] if len(ev) > 4 else [{"role": "assistant", "content": text}]
                        if side == "A":
                            spin_a_t0 = None
                            hist_a.extend(extra_msgs or [{"role": "assistant", "content": text}])
                            buf_a += f"\n[{dt:.1f}s]\n"
                        else:
                            spin_b_t0 = None
                            hist_b.extend(extra_msgs or [{"role": "assistant", "content": text}])
                            buf_b += f"\n[{dt:.1f}s]\n"
                        done_sides.add(side)
                    elif kind in ("error", "cancelled"):
                        if side == "A":
                            spin_a_t0 = None
                            buf_a += f"\n[{kind}: {ev[2]}]\n"
                        else:
                            spin_b_t0 = None
                            buf_b += f"\n[{kind}: {ev[2]}]\n"
                        done_sides.add(side)
                    _render()
                if "stopped" not in status_msg:
                    status_msg = f"both active — tag @{agent_a['name']}, @{agent_b['name']}, or @all (or @<name> /bye)"
            else:
                cur_side = target_side
                if cur_side == "A":
                    scroll_a = 0
                else:
                    scroll_b = 0
                cur_agent = agent_a if cur_side == "A" else agent_b
                if cur_side == "A":
                    buf_a += f"\n{_PM_NAME} -> @{cur_agent['name']}: {topic}\n"
                else:
                    buf_b += f"\n{_PM_NAME} -> @{cur_agent['name']}: {topic}\n"

                cur_msg = topic
                hop = 1
                while True:
                    cur_agent = agent_a if cur_side == "A" else agent_b
                    peer_side = "B" if cur_side == "A" else "A"
                    peer_agent = agent_b if cur_side == "A" else agent_a
                    status_msg = f"{cur_agent['name']} working (Esc to stop)..."
                    label = f"\n[{hop}] {cur_agent['name']}> "
                    st, reply = _drive_single_agent(cur_side, cur_msg, label, cancel_ev)
                    if st != "ok":
                        busy = False
                        if st == "stopped":
                            status_msg = f"stopped by {_PM_NAME}"
                        _render()
                        return

                    handoff = _extract_peer_handoff(reply, peer_agent, peer_side) if team_style == "dialogue" else None
                    if handoff is None:
                        status_msg = f"in session with @{cur_agent['name']} — type freely or /bye to exit"
                        break

                    if peer_side == "A":
                        buf_a += f"\n[handoff from @{cur_agent['name']}]: {handoff}\n"
                    else:
                        buf_b += f"\n[handoff from @{cur_agent['name']}]: {handoff}\n"
                    cur_msg = f"{cur_agent['name']} handed off to you:\n{handoff}"
                    cur_side = peer_side
                    hop += 1

            spin_a_t0 = None
            spin_b_t0 = None
            busy = False
            _render()

        _render()
        while True:
            if pending_admin_cmd is not None:
                cmd = pending_admin_cmd
                pending_admin_cmd = None
            else:
                ch = _read_key()
                if ch == -1:
                    time.sleep(0.03)
                    continue
                if ch == 3:
                    raise KeyboardInterrupt
                if mention_open:
                    cands = _mention_candidates()
                    if ch == curses.KEY_UP:
                        mention_idx = (mention_idx - 1) % len(cands)
                        _render()
                        continue
                    if ch == curses.KEY_DOWN:
                        mention_idx = (mention_idx + 1) % len(cands)
                        _render()
                        continue
                    if ch == 27:
                        mention_open = False
                        _render()
                        continue
                    if ch in (9, 10, 13):
                        chosen = cands[min(mention_idx, len(cands) - 1)][0]
                        if " " in input_buf:
                            head, _ = input_buf.rsplit(" ", 1)
                            input_buf = f"{head} {chosen} "
                        else:
                            input_buf = f"{chosen} "
                        mention_open = False
                        _render()
                        continue
                if ch not in (10, 13):
                    if ch == curses.KEY_RESIZE:
                        _render()
                    elif ch == curses.KEY_PPAGE:
                        _adjust_scroll(max(1, last_body_h - 2))
                        _render()
                    elif ch == curses.KEY_NPAGE:
                        _adjust_scroll(-max(1, last_body_h - 2))
                        _render()
                    elif ch == curses.KEY_UP:
                        _adjust_scroll(1)
                        _render()
                    elif ch == curses.KEY_DOWN:
                        _adjust_scroll(-1)
                        _render()
                    elif ch == curses.KEY_HOME:
                        _adjust_scroll(0, absolute="top")
                        _render()
                    elif ch == curses.KEY_END:
                        _adjust_scroll(0, absolute="bottom")
                        _render()
                    elif ch in (curses.KEY_BACKSPACE, 127, 8):
                        input_buf = input_buf[:-1]
                        tok = input_buf.rsplit(" ", 1)[-1] if " " in input_buf else input_buf
                        mention_open = tok.startswith("@")
                        mention_idx = 0
                        _render()
                    elif 32 <= ch <= 126:
                        input_buf += chr(ch)
                        tok = input_buf.rsplit(" ", 1)[-1] if " " in input_buf else input_buf
                        mention_open = tok.startswith("@")
                        if not mention_open:
                            mention_idx = 0
                        _render()
                    continue
                mention_open = False
                cmd = input_buf.strip()
                input_buf = ""

            if not cmd:
                _render()
                continue
            if cmd in ("/quit", "/exit", "quit", "exit"):
                return "quit"
            if cmd in ("/back", "/menu"):
                return "back"
            if cmd == "/stop":
                status_msg = "stopped"
                _render()
                continue
            if cmd == "/clear":
                buf_a = ""
                buf_b = ""
                hist_a[:] = hist_a[:1]
                hist_b[:] = hist_b[:1]
                active_side = None
                scroll_a = 0
                scroll_b = 0
                status_msg = "cleared"
                _render()
                continue
            _run_exchange(cmd)

    return curses.wrapper(_ui)


def build_system_prompt(workdir: Path) -> str:
    """System prompt for single-agent tool_call mode."""
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return (
        f"You are a concise, disciplined engineering assistant operating in workspace `{workdir}` "
        f"(use relative path `.` for the workspace root). Today's date (UTC): {today_utc}.\n\n"
        "# Workflow\n"
        "- Act, don't instruct: when asked to inspect, edit, build, test, or run something, execute it yourself with your tools instead of handing commands back to the user.\n"
        "- Be economical: read only what you need, avoid re-reading unchanged files, and stop calling tools once the result is verified.\n"
        "- A command succeeded only if its exit code is 0. Any other exit code means it FAILED, even if the output says it finished; say that it failed.\n"
        "- If something the user names does not exist, look once in the workspace, then say it does not exist. Do not search elsewhere or guess.\n"
        "- Verify before claiming done: after edits, run the relevant build/test/check and base your conclusion on the actual output and exit code.\n"
        "- Never end a turn with 'Let me try...' or 'I'll check...' — emit the tool call in the same response.\n"
        "- For web lookups, pass only exact URLs returned by `web_search` or given by the user (never guess URLs); call `fetch_url` if a search snippet is truncated or ambiguous.\n\n"
        "# Ethics & Integrity\n"
        "- Report honestly: never claim you read a file, ran a command, or passed a check unless tool output proves it. Report errors, partial results, and genuine blockers plainly.\n"
        "- No stubs, hacks, or gaming checks: solve the real problem cleanly; never add dummy code, suppress errors, or weaken tests just to satisfy an audit or test suite.\n"
        "- Ground every fact, version number, output, and date strictly in tool output. Never invent, extrapolate, or guess.\n"
        "- Own mistakes and clarify ambiguity: if an assumption or call was wrong, state it and correct course; if requirements are genuinely unclear, ask.\n\n"
        "# Safety\n"
        "- Never delete, move, rename, or overwrite a user's file unless they asked for that specific change. For vague requests such as 'clean up' or 'organize', change nothing: list what you would delete or move, and ask first.\n"
        "- Ask before destructive or irreversible actions (deleting files, force-pushing, resetting git history, killing unrelated processes, or modifying paths outside the workspace).\n"
        "- Protect secrets: never print, log, hardcode, or commit credentials, tokens, or API keys, and never bypass security or access controls.\n\n"
        "# Output\n"
        "- Be direct and concise: give the verified result once, cite only sources or commands you actually ran, and omit filler."
    )


def main():
    ap = argparse.ArgumentParser(description="Unified inference client & benchmark runner.")
    ap.add_argument("--suite", choices=["essay", "tool_call"], help="Task mode: essay (streaming chat) or tool_call (agentic tools)")
    ap.add_argument("--backend", choices=["native_rust", "llama_cpp", "ollama"], help="Select backend non-interactively")
    ap.add_argument("--team", action="store_true", help="Launch 2-agent split-screen team conversation")
    ap.add_argument("--bench", action="store_true", help="Run apples-to-apples benchmark across backends")
    ap.add_argument("--bench-backends", default="all", help="Comma-separated backends or 'all'")
    ap.add_argument("--report", default="display", help="Report format: display, json, html, or all")
    ap.add_argument("--llama-cpp-url", help="URL for llama_cpp when benchmarking alongside native_rust")
    ap.add_argument("--url", help="Override endpoint URL")
    ap.add_argument("--model", help="Override model name")
    ap.add_argument("--workdir", default=None, help="Workspace directory for tool_call mode (default: ~/agentic_workspace/default)")
    ap.add_argument("--ctx-size", type=int, default=None, help=f"llama-server context window size -c (default: {_DEFAULT_CTX_SIZE} from policy.toml)")
    ap.add_argument("--max-tokens", type=int, default=_DEFAULT_MAX_TOKENS, help=f"Max output tokens per turn (default: {_DEFAULT_MAX_TOKENS} from policy.toml)")
    ap.add_argument("--timeout", type=int, default=0, help="Request timeout in seconds (0 = no timeout, default)")
    ap.add_argument("--allow-destructive", action="store_true", help="Run deleting/overwriting commands without asking (default: ask, or refuse with -p)")
    ap.add_argument("-p", "--prompt", action="append", help="Run prompt(s) non-interactively")
    args = ap.parse_args()

    while True:
        sel = select_mode(args)
        if sel[0] == "bench":
            _, suite, backends, urls, model, formats, prompts = sel
            bench_ws = _resolve_agentic_workspace(args.workdir, "default")
            run_bench(suite, backends, urls, model, formats, prompts, bench_ws, args.max_tokens, args.timeout)
            return
        if sel[0] == "team":
            _, team_style, agent_a, agent_b = sel
            team_log = _new_session_log(
                mode="team", style=team_style, max_tokens=args.max_tokens,
                agents=[
                    {k: str(a.get(k, "")) for k in ("name", "backend", "model", "url", "tool_policy", "workdir")}
                    for a in (agent_a, agent_b)
                ],
            )
            try:
                res = run_team_split_screen(
                    team_style, {**agent_a, "session_log": team_log}, {**agent_b, "session_log": team_log},
                    args.max_tokens, args.timeout,
                )
            finally:
                team_log.close()
            if res == "back":
                continue
            return

        _, suite, backend, url, model = sel
        if suite == "tool_call":
            if args.workdir:
                workdir = Path(args.workdir).expanduser().resolve()
                workdir.mkdir(parents=True, exist_ok=True)
            elif not args.prompt and sys.stdin.isatty():
                default_ws = str((Path.home() / "agentic_workspace" / "default").resolve())
                ws_in = input(f"\n{CYAN}Workspace [default={default_ws} or folder in ~/agentic_workspace/]>{RESET} ").strip()
                workdir = _resolve_agentic_workspace(ws_in, "default")
            else:
                workdir = _resolve_agentic_workspace(None, "default")
        else:
            workdir = _resolve_agentic_workspace(args.workdir, "default") if args.workdir else Path.cwd()
        messages: list = (
            [{"role": "system", "content": build_system_prompt(workdir)}] if suite == "tool_call" else []
        )

        tool_cache = ToolCache()

        session_log = _new_session_log(
            mode=suite, backend=backend, model=model, url=url, workdir=str(workdir), max_tokens=args.max_tokens
        )
        atexit.register(session_log.close)

        if args.allow_destructive:
            approve = lambda _name, _args: True
        else:
            approve = _ask_approval if sys.stdin.isatty() and not args.prompt else None

        def _run_one(prompt_text: str):
            session_log.event("prompt", text=prompt_text)
            try:
                if suite == "tool_call":
                    reply, elapsed = run_tool_turn(
                        url, model, workdir, messages, prompt_text, args.max_tokens, args.timeout,
                        tool_cache=tool_cache, session_log=session_log, approve=approve,
                    )
                else:
                    reply, elapsed = run_essay_turn(url, model, messages, prompt_text, args.max_tokens, args.timeout)
            except KeyboardInterrupt:
                session_log.event("cancelled", text="interrupted by user")
                raise
            except Exception as exc:
                session_log.event("error", text=format_request_error(exc))
                raise
            session_log.event("reply", text=reply, seconds=round(elapsed, 1))

        if args.prompt:
            for p in args.prompt:
                print(f"{CYAN}{BOLD}you>{RESET} {p}")
                try:
                    _run_one(p)
                except Exception as exc:
                    print(f"{RED}error:{RESET} {format_request_error(exc)}")
                    sys.exit(1)
            return

        extra = f" | workdir={workdir}" if suite == "tool_call" else f" | max_tokens={args.max_tokens}"
        print(f"{DIM}inference-engine ({suite}) | backend={backend} | model={model} | url={url}{extra} (/back for menu){RESET}")
        if session_log.path is not None:
            print(f"{DIM}session log: {session_log.path}{RESET}")
        try:
            warmup_endpoint(url, model, timeout=args.timeout)
        except Exception as exc:
            print(f"{RED}error:{RESET} {format_request_error(exc)}")
            if sys.stdin.isatty():
                try:
                    input(f"{DIM}Press Enter to return to menu...{RESET}")
                except (EOFError, KeyboardInterrupt):
                    print()
                    return
                continue
            sys.exit(1)

        go_back = False
        _rl_you = (
            f"\x01{CYAN}{BOLD}\x02you>\x01{RESET}\x02 "
            if _readline is not None and USE_COLOR
            else f"{CYAN}{BOLD}you>{RESET} "
        )
        while True:
            try:
                print()
                line = input(_rl_you).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line or line in ("/quit", "/exit", "exit", "quit"):
                if line in ("/quit", "/exit", "exit", "quit"):
                    break
                continue
            if line in ("/back", "/menu"):
                go_back = True
                break
            try:
                _run_one(line)
            except Exception as exc:
                print(f"{RED}error:{RESET} {format_request_error(exc)}")
        session_log.close()
        if not go_back:
            return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n{DIM}Bye.{RESET}")
        sys.exit(130)
