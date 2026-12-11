#!/usr/bin/env python3
"""littlebit-run train: turn Qwen3-0.6B into a real (trained) LittleBit model on your own GPU.

    littlebit-run train                    # quick preset: ~2M tokens, under an hour on a modern GPU
    littlebit-run train --preset standard  # ~10M tokens
    littlebit-run train --preset full      # the published 100M-token recipe (a day or more; resumable)
    littlebit-run train --minutes 60       # stop after an hour; rerun the same command to continue

This is quantization-aware training with distillation (train/train_qat.py): the original model
teaches its 0.55-bit LittleBit-2 copy. It is *not* the instant initialization of
tools/make_synthetic.py, whose output is only good for checking the arithmetic.

Each session writes runs/<name>/session-N/. A stopped run resumes from the newest resume.pt. When the
token budget is reached the checkpoint is converted to GGUF and the before/after quality is reported.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import littlebit_run as lr

TRAIN_VENV = lr.ROOT / ".venv-train"
TRAIN_PY = TRAIN_VENV / ("Scripts/python.exe" if lr.IS_WIN else "bin/python")
RUNS = lr.CACHE / "train"
PRESETS = {  # tokens, description
    "quick": (2_097_152, "about 2M tokens: a first real result"),
    "standard": (10_485_760, "about 10M tokens: clearly better than quick"),
    "full": (100_000_000, "100M tokens: the repo's published recipe"),
}
MODEL = "Qwen3-0.6B"


def ensure_train_env() -> Path:
    probe = "import torch, transformers, datasets, pyarrow; assert torch.cuda.is_available()"
    if (
        TRAIN_PY.is_file()
        and subprocess.run([str(TRAIN_PY), "-c", probe], capture_output=True).returncode
        == 0
    ):
        return TRAIN_PY
    if (
        TRAIN_PY.is_file()
        and subprocess.run(
            [str(TRAIN_PY), "-c", "import torch"], capture_output=True
        ).returncode
        == 0
    ):
        out = subprocess.run(
            [str(TRAIN_PY), "-c", "import torch; print(torch.cuda.is_available())"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if out == "False":
            raise lr.Fatal(
                "PyTorch cannot see a CUDA GPU",
                "Training needs an NVIDIA GPU with about 8 GB of memory and a current driver.",
                "Check `nvidia-smi`. Training on the CPU would take weeks.",
            )
    lr.say(
        "setting up the training environment in .venv-train (CUDA PyTorch, ~3 GB, one time)"
    )
    if not TRAIN_PY.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(TRAIN_VENV)], check=True)
    pip = [str(TRAIN_PY), "-m", "pip", "install", "-q"]
    ok = (
        subprocess.run(
            pip + ["torch", "--index-url", "https://download.pytorch.org/whl/cu126"]
        ).returncode
        == 0
    )
    ok = (
        ok
        and subprocess.run(
            pip + ["-r", str(lr.ROOT / "train" / "requirements.txt")]
        ).returncode
        == 0
    )
    if not ok:
        raise lr.Fatal(
            "could not install the training dependencies",
            "pip failed; see its output above.",
        )
    if (
        subprocess.run([str(TRAIN_PY), "-c", probe], capture_output=True).returncode
        != 0
    ):
        raise lr.Fatal(
            "PyTorch cannot see a CUDA GPU",
            "Training needs an NVIDIA GPU (about 8 GB) and a current driver.",
        )
    return TRAIN_PY


def sessions(run: Path) -> list[Path]:
    return sorted(
        (p for p in run.glob("session-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[1]),
    )


def latest_resume(run: Path) -> Path | None:
    for session in reversed(sessions(run)):
        if (session / "resume.pt").is_file():
            return session / "resume.pt"
    return None


def fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"
    return f"{seconds // 60}m {seconds % 60:02d}s"


def run_trainer(cmd: list[str], log_path: Path, total_steps: int) -> int:
    """Run the trainer, keep its full log, and show a one-line progress view."""
    env = dict(
        os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1", HF_HUB_DISABLE_TELEMETRY="1"
    )
    env["PYTHONPATH"] = str(lr.ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    tty = sys.stdout.isatty()
    with open(log_path, "a", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=lr.ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                text = line.strip()
                data = None
                if text.startswith("{") and text.endswith("}"):
                    try:
                        data = json.loads(text)
                    except ValueError:
                        pass
                if data and "loss" in data:
                    step, rate = data["step"], data["tokens_per_second"]
                    msg = (
                        f"step {step}/{total_steps} ({step / max(total_steps, 1):.0%})  "
                        f"{rate:,.0f} tok/s  loss {data['loss']:.3f}  "
                        f"about {fmt_time(data['token_budget_eta_seconds'])} left"
                    )
                    print(
                        ("\r" + msg.ljust(100)) if tty else msg,
                        end="" if tty else "\n",
                        flush=True,
                    )
                elif data and "student_progress_perplexity" in data:
                    if tty:
                        print()
                    lr.say(
                        f"quality check at {data['tokens']:,} tokens: perplexity "
                        f"{data['student_progress_perplexity']:.2f} (lower is better)"
                    )
                elif (
                    text.startswith("{")
                    or text.startswith('"')
                    or text in ("}", "]")
                    or text.startswith("]")
                ):
                    continue  # multi-line JSON (plan, summary): kept in the log
                elif any(
                    k in text
                    for k in (
                        "Tokenizing",
                        "Saved token cache",
                        "Corpus:",
                        "Preparing LittleBit",
                        "Starting at step",
                        "Saved resume.pt",
                        "C4 validation:",
                        "Error",
                        "error",
                        "Traceback",
                        "OutOfMemory",
                        "out of memory",
                    )
                ):
                    if tty:
                        print()
                    print("  " + text, flush=True)
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait()
            print()
            lr.say(
                "stopped. Progress up to the last 30-minute save is kept; rerun the same command to continue."
            )
            return 130
        code = proc.wait()
        if tty:
            print()
        return code


def explain_failure(log_path: Path) -> lr.Fatal:
    text = log_path.read_text(encoding="utf-8", errors="replace")[-20000:]
    if "OutOfMemoryError" in text or "CUDA out of memory" in text:
        return lr.Fatal(
            "the GPU ran out of memory",
            "Training Qwen3-0.6B needs roughly 6-8 GB of GPU memory.",
            "Close other GPU programs (games, browsers with video), or rerun with --seq-len 512.",
        )
    if "expected a clean upstream checkout" in text:
        return lr.Fatal(
            "the cached upstream LittleBit code is modified or at the wrong revision",
            hint=f"Delete {RUNS / 'upstream'} and rerun.",
        )
    if "token cache does not match" in text:
        return lr.Fatal(
            "the run's settings changed between sessions",
            "Resumed sessions must keep --seq-len and the token budget.",
            "Use the original settings, or start fresh with --name <new-name>.",
        )
    tail = [line for line in text.splitlines() if line.strip()][-1:] or ["(no output)"]
    return lr.Fatal(
        "training stopped with an error", tail[0][:300], f"Full log: {log_path}"
    )


def report(summary: dict, gguf: Path | None) -> None:
    def ppl(key: str) -> str:
        value = summary.get(key)
        return f"{value:.2f}" if isinstance(value, (int, float)) else "?"

    print()
    lr.say("training finished")
    print(f"  tokens trained:      {summary.get('training_tokens', 0):,}")
    print("  perplexity (lower is better)       original model   LittleBit student")
    print(
        f"    WikiText-2 test                  {ppl('teacher_perplexity'):>14}   {ppl('student_perplexity'):>17}"
    )
    print(
        f"    C4 validation (unseen web text)  {ppl('teacher_c4_validation_perplexity'):>14}   "
        f"{ppl('student_c4_validation_perplexity'):>17}"
    )
    if gguf:
        print(f"\n  GGUF: {gguf}  ({gguf.stat().st_size / 1e6:.0f} MB)")
        print(f'  chat:    littlebit-run "{gguf}"')
        print(f'  web UI:  littlebit-run "{gguf}" --ui')


def convert(checkpoint: Path, out: Path, embd_type: str) -> Path:
    py = lr.ensure_converter_env()
    lr.say(f"converting the trained checkpoint to GGUF ({embd_type} embeddings)")
    cmd = [
        str(py),
        str(lr.ROOT / "convert_littlebit_to_gguf.py"),
        str(checkpoint),
        "--outfile",
        str(out),
        "--embd-type",
        embd_type,
        "--validate",
        "2",
        "--binary-dir",
        str(lr.BIN_DIR),
    ]
    proc = subprocess.run(cmd, cwd=lr.ROOT, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith(("Compressed projections", "File:")):
            print("  " + line)
    if proc.returncode != 0:
        raise lr.Fatal(
            "GGUF conversion failed", (proc.stderr.strip().splitlines() or ["?"])[-1]
        )
    return out


MAX_SESSION_MINUTES = (
    660  # the trainer's own cap (it was written for Kaggle's 12-hour sessions)
)


def gpu_memory_mib() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return 0


def train_session(
    py: Path, run: Path, name: str, tokens: int, steps: int, args
) -> tuple[dict | None, Path]:
    """Run one trainer session. Returns (summary, session dir); summary is None if the user stopped it."""
    resume = latest_resume(run)
    existing = sessions(run)
    last = existing[-1] if existing else None
    # reuse a session folder that never produced a checkpoint (it may hold a finished token cache)
    if last and not any(
        (last / f).exists() for f in ("resume.pt", "littlebit", "summary.json")
    ):
        out = last
    else:
        out = run / f"session-{len(existing) + 1}"
    out.mkdir(parents=True, exist_ok=True)
    minutes = min(args.minutes or MAX_SESSION_MINUTES, MAX_SESSION_MINUTES)
    cmd = [
        str(py),
        "-m",
        "train.train_qat",
        "--output",
        str(out),
        "--upstream",
        str(RUNS / "upstream"),
        "--tokens",
        str(tokens),
        "--seq-len",
        str(args.seq_len),
        # C4 adds general web text; four times the budget keeps the mix without tokenizing the whole shard
        "--c4-tokens",
        str(max(8_388_608, 4 * tokens)),
        "--minutes",
        str(minutes),
        "--threads",
        str(min(8, lr.default_threads())),
    ]
    if args.offload == "on" or (args.offload == "auto" and gpu_memory_mib() < 12_000):
        # Adam's state (~1.9 GB) lives in system RAM: same math, fits 8 GB GPUs, ~15% slower
        cmd.append("--offload-optimizer")
    if resume:
        cmd += ["--resume", str(resume)]
        cache = resume.with_name("tokens.pt")
        if cache.is_file() and cache.parent != out:
            cmd += ["--token-cache", str(cache)]
        lr.say(f"resuming {name} from {resume.parent.name}")
    else:
        lr.say(
            f"training {MODEL} -> LittleBit-2 at 0.55 bits/weight, {tokens:,} tokens ({name})"
        )
        lr.say(
            "the first run downloads the model and training text (~1.6 GB) and prepares the data"
        )
    lr.say(
        f"log: {out / 'train.log'}   (Ctrl+C stops; rerun to continue from the last save)"
    )
    code = run_trainer(cmd, out / "train.log", steps)
    if code == 130:
        return None, out
    if code != 0:
        raise explain_failure(out / "train.log")
    return json.loads((out / "summary.json").read_text()), out


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="littlebit-run train",
        description=f"Train a real LittleBit-2 version of {MODEL} on your NVIDIA GPU (distillation from the "
        "original model), then convert it to GGUF.",
        epilog="presets: "
        + "; ".join(f"{k} = {v[1]}" for k, v in PRESETS.items())
        + ".  Rerunning the same command resumes an unfinished run.",
    )
    p.add_argument("--preset", choices=PRESETS, default="quick")
    p.add_argument("--tokens", type=int, help="token budget (overrides --preset)")
    p.add_argument(
        "--minutes",
        type=float,
        default=0,
        help="stop this session after N minutes (0 = until done)",
    )
    p.add_argument("--name", help="run name (default: qwen3-0.6b-<preset>)")
    p.add_argument(
        "--seq-len",
        type=int,
        default=1024,
        help="training sequence length (default 1024, fits 8 GB GPUs; the published run used 2048)",
    )
    p.add_argument(
        "--embd-type",
        default="q4_k",
        choices=["f16", "q8_0", "q6_k", "q4_k"],
        help="embedding type in the final GGUF (default q4_k, the smallest)",
    )
    p.add_argument(
        "--offload",
        choices=["auto", "on", "off"],
        default="auto",
        help="keep optimizer state in system RAM (auto: on for GPUs under 12 GB)",
    )
    p.add_argument(
        "--fresh",
        action="store_true",
        help="delete any run with the same name, finished or not, including its GGUF, and start over",
    )
    p.add_argument(
        "--status", action="store_true", help="show the run's progress and exit"
    )
    args = p.parse_args(argv)

    tokens = args.tokens or PRESETS[args.preset][0]
    name = (
        args.name
        or f"qwen3-0.6b-{args.preset if not args.tokens else f'{tokens // 1_000_000}m'}"
    )
    run = RUNS / name
    try:
        if args.status:
            for s in sessions(run):
                summary = s / "summary.json"
                state = json.loads(summary.read_text()) if summary.is_file() else {}
                print(
                    f"{s.name}: {state.get('training_tokens', 'in progress or stopped')} tokens, "
                    f"stop={state.get('stop', '-')}"
                )
            return 0
        if args.fresh and run.exists():
            import shutil

            shutil.rmtree(run)
        done = [
            s
            for s in sessions(run)
            if (s / "summary.json").is_file()
            and json.loads((s / "summary.json").read_text()).get("stop")
            == "token budget"
        ]
        if done:
            final = done[-1]
            gguf = run / f"littlebit-{name}-{args.embd_type}.gguf"
            if not gguf.is_file():
                lr.build()
                convert(final / "littlebit", gguf, args.embd_type)
            report(json.loads((final / "summary.json").read_text()), gguf)
            lr.say(
                "this run is complete (use --fresh to train it again, or --name for a new run)"
            )
            return 0

        py = ensure_train_env()
        lr.build()  # converter needs ggml-base for q4_k / q6_k embeddings
        steps = tokens // (args.seq_len * 2)
        while True:
            summary, out = train_session(py, run, name, tokens, steps, args)
            if summary is None:
                return 130
            if summary.get("stop") == "token budget":
                break
            if args.minutes:
                lr.say(
                    f"session stopped at {summary.get('training_tokens', 0):,}/{tokens:,} tokens "
                    "(--minutes reached); rerun the same command to continue"
                )
                return 0
            lr.say("session time limit reached; continuing in a new session")
        gguf = convert(
            out / "littlebit",
            run / f"littlebit-{name}-{args.embd_type}.gguf",
            args.embd_type,
        )
        report(summary, gguf)
        return 0
    except lr.Fatal as e:
        e.show()
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
