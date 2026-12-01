"""LittleBit desktop app: pick a model, press Start, chat in the browser.

A small tkinter window over littlebit_run.py. In the packaged app (PyInstaller) the runtime,
chat page and this script live next to LittleBit.exe; from a checkout it uses build/bin.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import urllib.request
import webbrowser
from collections import deque
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

FROZEN = getattr(sys, "frozen", False)
if FROZEN:
    BUNDLE = Path(sys._MEIPASS)  # type: ignore[attr-defined]
    os.environ.setdefault("LITTLEBIT_HOME", str(BUNDLE))
    os.environ.setdefault("LITTLEBIT_BUILD_DIR", str(BUNDLE / "runtime"))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import littlebit_run as lr  # noqa: E402

APP_STATE = lr.CACHE / "app.json"
LOG_FILE = lr.CACHE / "server.log"

# (label, Hugging Face spec, size text, note)
CATALOG = [
    (
        "Qwen3 1.7B (best answers)",
        "unsloth/Qwen3-1.7B-GGUF/Qwen3-1.7B-Q4_K_M.gguf",
        "1.1 GB",
        "Standard model. Good general chat; needs about 2 GB of memory.",
    ),
    (
        "LittleBit Qwen3 0.6B (experimental)",
        "DaddyDevam/littlebit-qwen3-0.6b/littlebit-qwen3-0.6b-q4_k.gguf",
        "131 MB",
        "Sub-1-bit research model. Very small, but answers are often off-topic or repetitive.",
    ),
    (
        "SmolLM2 135M (tiny, fast)",
        "bartowski/SmolLM2-135M-Instruct-GGUF/SmolLM2-135M-Instruct-Q4_K_M.gguf",
        "105 MB",
        "Very fast on any PC; simple answers only.",
    ),
]


def cached_path(spec: str) -> Path:
    repo_a, repo_b, file = spec.split("/", 2)
    return lr.CACHE / "hf" / f"{repo_a}__{repo_b}" / "main" / file


def load_state() -> dict:
    try:
        return json.loads(APP_STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(state: dict) -> None:
    try:
        APP_STATE.parent.mkdir(parents=True, exist_ok=True)
        APP_STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except OSError:
        pass


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.events: queue.Queue = queue.Queue()
        self.server: subprocess.Popen | None = None
        self.url = ""
        self.state = load_state()
        self.busy = False

        root.title("LittleBit")
        root.geometry("620x500")
        root.minsize(560, 460)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Segoe UI", 20, "bold"))
        style.configure("Sub.TLabel", font=("Segoe UI", 10), foreground="#555")
        style.configure("Big.TButton", font=("Segoe UI", 12, "bold"), padding=(18, 10))
        style.configure("Note.TLabel", font=("Segoe UI", 9), foreground="#555")

        outer = ttk.Frame(root, padding=20)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="LittleBit", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            outer,
            text="Chat with AI models privately. Everything runs on this computer.",
            style="Sub.TLabel",
        ).pack(anchor="w", pady=(0, 14))

        ttk.Label(outer, text="1.  Choose a model", font=("Segoe UI", 11, "bold")).pack(
            anchor="w"
        )
        tree_frame = ttk.Frame(outer)
        tree_frame.pack(fill="both", expand=True, pady=(6, 4))
        self.tree = ttk.Treeview(
            tree_frame,
            columns=("size", "status"),
            show="headings",
            height=6,
            selectmode="browse",
        )
        self.tree.heading("#0", text="Model")
        self.tree.configure(show="tree headings")
        self.tree.heading("size", text="Size")
        self.tree.heading("status", text="")
        self.tree.column("#0", width=330)
        self.tree.column("size", width=80, anchor="e")
        self.tree.column("status", width=120, anchor="center")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.show_note())
        self.tree.bind("<Double-1>", lambda e: self.start())

        row = ttk.Frame(outer)
        row.pack(fill="x")
        self.note = ttk.Label(
            row, text="", style="Note.TLabel", wraplength=420, justify="left"
        )
        self.note.pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Open a model file…", command=self.open_file).pack(
            side="right"
        )

        ttk.Label(outer, text="2.  Start chatting", font=("Segoe UI", 11, "bold")).pack(
            anchor="w", pady=(14, 6)
        )
        actions = ttk.Frame(outer)
        actions.pack(fill="x")
        self.start_btn = ttk.Button(
            actions, text="Start", style="Big.TButton", command=self.start
        )
        self.start_btn.pack(side="left")
        self.open_btn = ttk.Button(
            actions, text="Open chat window", command=self.open_chat
        )
        self.stop_btn = ttk.Button(actions, text="Stop", command=self.stop)

        self.progress = ttk.Progressbar(outer, mode="determinate", maximum=1000)
        self.status = ttk.Label(
            outer, text="Ready.", style="Sub.TLabel", wraplength=560, justify="left"
        )
        self.status.pack(anchor="w", pady=(12, 0))

        self.populate()
        lr.SAY = lambda msg: self.events.put(("status", msg))
        lr.PROGRESS = lambda done, total: self.events.put(("progress", (done, total)))
        root.after(100, self.pump)

    # ------------------------------------------------------------------ model list
    def populate(self) -> None:
        self.tree.delete(*self.tree.get_children())
        self.items: dict[str, tuple[str, str]] = {}  # iid -> (kind, value)
        for label, spec, size, _ in CATALOG:
            iid = self.tree.insert(
                "",
                "end",
                text=label,
                values=(
                    size,
                    "Downloaded" if cached_path(spec).is_file() else "Download",
                ),
            )
            self.items[iid] = ("hf", spec)
        for path in self.state.get("files", []):
            p = Path(path)
            if p.is_file():
                iid = self.tree.insert(
                    "",
                    "end",
                    text=p.name,
                    values=(
                        f"{p.stat().st_size / 1e9:.1f} GB"
                        if p.stat().st_size > 1e9
                        else f"{p.stat().st_size / 1e6:.0f} MB",
                        "Your file",
                    ),
                )
                self.items[iid] = ("file", str(p))
        last = self.state.get("last")
        pick = next(
            (i for i, v in self.items.items() if v[1] == last), next(iter(self.items))
        )
        self.tree.selection_set(pick)
        self.tree.focus(pick)
        self.show_note()

    def selected(self) -> tuple[str, str] | None:
        sel = self.tree.selection()
        return self.items.get(sel[0]) if sel else None

    def show_note(self) -> None:
        item = self.selected()
        text = ""
        if item and item[0] == "hf":
            text = next(n for _, s, _, n in CATALOG if s == item[1])
        elif item:
            text = item[1]
        self.note.configure(text=text)

    def open_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Open a model",
            filetypes=[("GGUF models", "*.gguf"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            lr.preflight(lr.read_gguf(Path(path)))
        except lr.Fatal as e:
            self.error(e)
            return
        files = [f for f in self.state.get("files", []) if f != path]
        self.state["files"] = [path] + files[:9]
        self.state["last"] = path
        save_state(self.state)
        self.populate()

    # ------------------------------------------------------------------ run
    def start(self) -> None:
        if self.busy or self.server:
            return
        item = self.selected()
        if not item:
            return
        self.state["last"] = item[1]
        save_state(self.state)
        self.set_busy(True)
        threading.Thread(target=self.worker, args=item, daemon=True).start()

    def worker(self, kind: str, value: str) -> None:
        try:
            if kind == "hf":
                repo_a, repo_b, file = value.split("/", 2)
                self.events.put(
                    ("status", "Downloading the model. This only happens once…")
                )
                model = lr.hf_download(
                    f"{repo_a}/{repo_b}", "main", file, cached_path(value).parent
                )
                self.events.put(("refresh", None))
            else:
                model = Path(value)
            info = lr.read_gguf(model)
            lr.preflight(info)
            lr.build()
            port = lr.free_port("127.0.0.1", 8080)
            cmd = lr.server_command(lr.model_args(model, info), "127.0.0.1", port)
            self.events.put(("status", "Loading the model…"))
            LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            flags = subprocess.CREATE_NO_WINDOW if lr.IS_WIN else 0
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=flags,
            )
            tail: deque[str] = deque(maxlen=400)
            ready = threading.Event()

            def read_log():
                with open(LOG_FILE, "w", encoding="utf-8") as log:
                    for line in proc.stderr:
                        tail.append(line)
                        log.write(line)
                        if not ready.is_set() and "listening on http" in line:
                            ready.set()

            threading.Thread(target=read_log, daemon=True).start()
            url = f"http://localhost:{port}"
            deadline = time.time() + 600
            while time.time() < deadline and proc.poll() is None:
                if ready.is_set() and self.healthy(url):
                    break
                time.sleep(0.25)
            if proc.poll() is not None:
                time.sleep(0.3)
                problem = lr.diagnose("".join(tail)) or lr.Fatal(
                    "the model could not be started",
                    f"The AI engine stopped (code {proc.returncode}).",
                    f"Details are in {LOG_FILE}",
                )
                raise problem
            label = next(
                (name for name, spec, _, _ in CATALOG if spec == value), model.name
            )
            self.events.put(("started", (proc, url, label)))
        except lr.Fatal as e:
            self.events.put(("error", e))
        except Exception as e:  # noqa: BLE001  - show anything else as a readable message too
            self.events.put(
                ("error", lr.Fatal("something went wrong", f"{type(e).__name__}: {e}"))
            )

    @staticmethod
    def healthy(url: str) -> bool:
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                return r.status == 200
        except OSError:
            return False

    def open_chat(self) -> None:
        if self.url:
            webbrowser.open(self.url)

    def stop(self) -> None:
        if self.server:
            self.server.terminate()
            try:
                self.server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.server.kill()
        self.server = None
        self.url = ""
        self.open_btn.pack_forget()
        self.stop_btn.pack_forget()
        self.start_btn.configure(state="normal")
        self.tree.configure(selectmode="browse")
        self.status.configure(text="Stopped.")

    def on_close(self) -> None:
        self.stop()
        self.root.destroy()

    # ------------------------------------------------------------------ ui plumbing
    def set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.start_btn.configure(state="disabled" if busy else "normal")
        if busy:
            self.progress.configure(value=0, mode="indeterminate")
            self.progress.pack(fill="x", pady=(12, 0), before=self.status)
            self.progress.start(15)
        else:
            self.progress.stop()
            self.progress.pack_forget()

    def error(self, e: lr.Fatal) -> None:
        text = e.title[0].upper() + e.title[1:]
        body = "\n\n".join(x for x in (e.detail, e.hint) if x)
        self.status.configure(text=f"Problem: {e.title}")
        messagebox.showerror("LittleBit", f"{text}.\n\n{body}" if body else text)

    def pump(self) -> None:
        try:
            while True:
                kind, data = self.events.get_nowait()
                if kind == "status":
                    self.status.configure(text=data[0].upper() + data[1:])
                elif kind == "progress":
                    done, total = data
                    if total:
                        if str(self.progress.cget("mode")) != "determinate":
                            self.progress.stop()
                            self.progress.configure(mode="determinate")
                        self.progress.configure(value=done * 1000 / total)
                        self.status.configure(
                            text=f"Downloading… {done / 1e6:,.0f} of {total / 1e6:,.0f} MB"
                        )
                    if done == total:
                        self.progress.configure(mode="indeterminate")
                        self.progress.start(15)
                elif kind == "refresh":
                    sel = self.selected()
                    self.populate()
                    for iid, v in self.items.items():
                        if v == sel:
                            self.tree.selection_set(iid)
                elif kind == "started":
                    self.server, self.url, name = data
                    self.set_busy(False)
                    self.start_btn.configure(state="disabled")
                    self.tree.configure(selectmode="none")
                    self.open_btn.pack(side="left", padx=(10, 0))
                    self.stop_btn.pack(side="left", padx=(10, 0))
                    self.status.configure(
                        text=f"{name} is running. The chat opened in your web browser "
                        f"({self.url}). Keep this window open while you chat."
                    )
                    webbrowser.open(self.url)
                elif kind == "error":
                    self.set_busy(False)
                    self.error(data)
        except queue.Empty:
            pass
        if self.server and self.server.poll() is not None:
            code = self.server.returncode
            self.stop()
            self.status.configure(
                text=f"The AI engine stopped unexpectedly (code {code}). Details: {LOG_FILE}"
            )
        self.root.after(100, self.pump)


def selftest(args: list[str]) -> int:
    """`LittleBit.exe --selftest [model.gguf]`: Start, send one chat message, Stop, without a visible window.

    Writes the outcome to ~/.cache/littlebit-run/selftest.txt (a windowed exe has no console).
    """
    lines: list[str] = []
    globals()["save_state"] = lambda state: (
        None
    )  # don't add the test model to the user's list
    root = tk.Tk()
    root.withdraw()
    webbrowser.open = lambda url: lines.append(f"browser would open {url}")  # type: ignore[assignment]
    app = App(root)
    app.error = lambda e: lines.append(f"ERROR: {e.title} | {e.detail} | {e.hint}")  # type: ignore[method-assign]
    if args:
        app.state.setdefault("files", [])
        app.state["files"].insert(0, str(Path(args[0]).resolve()))
        app.populate()
    target = next(
        i
        for i, v in app.items.items()
        if (v[1] == str(Path(args[0]).resolve()) if args else True)
    )
    app.tree.selection_set(target)
    app.start()
    t0 = time.time()
    outcome = {"code": 1}

    def check():
        if app.url:
            try:
                body = (
                    b'{"messages":[{"role":"user","content":"Say hi"}],"max_tokens":16}'
                )
                req = urllib.request.Request(
                    app.url + "/v1/chat/completions",
                    body,
                    {"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=120) as r:
                    reply = json.load(r)["choices"][0]["message"]["content"]
                with urllib.request.urlopen(app.url + "/", timeout=10) as r:
                    page = r.read().decode("utf-8", "replace")
                lines.append(f"started in {time.time() - t0:.1f}s at {app.url}")
                lines.append(f"chat page served: {'LittleBit Chat' in page}")
                lines.append(f"reply: {reply!r}")
                outcome["code"] = 0
            except OSError as e:
                lines.append(f"ERROR talking to server: {e}")
            app.stop()
            lines.append(f"stopped: {app.server is None}")
            root.after(200, root.destroy)
        elif not app.busy or time.time() - t0 > 300:
            lines.append(f"failed; status: {app.status.cget('text')}")
            app.stop()
            root.destroy()
        else:
            root.after(250, check)

    root.after(500, check)
    root.mainloop()
    lines.insert(0, f"runtime: {lr.BIN_DIR} patched={lr.is_patched()} frozen={FROZEN}")
    (lr.CACHE / "selftest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return outcome["code"]


def main() -> None:
    if FROZEN and sys.stderr is None:
        # windowed build: keep a log of littlebit-run messages for troubleshooting
        lr.CACHE.mkdir(parents=True, exist_ok=True)
        sys.stderr = open(lr.CACHE / "app.log", "w", encoding="utf-8")  # noqa: SIM115
    if "--selftest" in sys.argv:
        sys.exit(selftest(sys.argv[sys.argv.index("--selftest") + 1 :]))
    root = tk.Tk()
    try:
        icon = (
            Path(sys._MEIPASS) if FROZEN else Path(__file__).parent
        ) / "littlebit.ico"  # type: ignore[attr-defined]
        if icon.is_file():
            root.iconbitmap(default=str(icon))
    except tk.TclError:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
