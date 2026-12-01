#!/usr/bin/env python3
"""littlebit-run: run a LittleBit (or ordinary) GGUF model with zero configuration.

    littlebit-run MODEL [options] [-- extra llama.cpp arguments]

MODEL can be
  * a local .gguf file (LittleBit or a standard llama.cpp GGUF),
  * a local LittleBit checkpoint directory (converted to GGUF once, then cached),
  * a Hugging Face id: owner/repo, owner/repo/file.gguf, hf://owner/repo[/file] or a
    https://huggingface.co/... URL.

Only the Python standard library is used. Converting a raw checkpoint needs PyTorch and
the repo's requirements; they are installed into the repo's .venv on first use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from collections import deque
from pathlib import Path

ROOT = Path(os.environ.get("LITTLEBIT_HOME") or Path(__file__).resolve().parent)
BUILD_DIR = Path(os.environ.get("LITTLEBIT_BUILD_DIR") or ROOT / "build")
BIN_DIR = BUILD_DIR / "bin"
CACHE = Path(
    os.environ.get("LITTLEBIT_CACHE")
    or (
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        / "littlebit-run"
    )
)
IS_WIN = os.name == "nt"
EXE = ".exe" if IS_WIN else ""
VENV_PY = ROOT / ".venv" / ("Scripts/python.exe" if IS_WIN else "bin/python")
SUPPORTED_ARCHS = ("llama", "qwen2", "qwen3")
CHECKPOINT_ARCHS = ("LlamaForCausalLM", "Qwen2ForCausalLM", "Qwen3ForCausalLM")
PATCH_MARKER = b"littlebit.format_version"
HF = "https://huggingface.co"


# ----------------------------------------------------------------------------- output


def _color(code: str) -> str:  # sys.stderr is None in a windowed app
    ok = (
        sys.stderr is not None
        and sys.stderr.isatty()
        and not os.environ.get("NO_COLOR")
    )
    return f"\033[{code}m" if ok else ""


# Optional hooks for a GUI front end: SAY(msg) receives status lines, PROGRESS(done, total) download bytes.
SAY = None
PROGRESS = None


def say(msg: str) -> None:
    if SAY:
        SAY(msg)
    if sys.stderr is not None:
        print(
            f"{_color('36')}littlebit-run:{_color('0')} {msg}",
            file=sys.stderr,
            flush=True,
        )


class Fatal(Exception):
    """An error shown to the user as a short explanation (no traceback)."""

    def __init__(self, title: str, detail: str = "", hint: str = ""):
        super().__init__(title)
        self.title, self.detail, self.hint = title, detail, hint

    def show(self) -> None:
        print(f"\n{_color('31;1')}error:{_color('0')} {self.title}", file=sys.stderr)
        if self.detail:
            print(f"  {self.detail}", file=sys.stderr)
        if self.hint:
            print(f"  {_color('33')}hint:{_color('0')} {self.hint}", file=sys.stderr)


# ----------------------------------------------------------------------------- GGUF header

GGUF_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
STRING, ARRAY = 8, 9
# ggml type ids from the pinned ggml.h; only the ones worth naming are listed
GGML_TYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    40: "NVFP4",
    41: "Q1_0",
    42: "Q2_0",
    43: "F8_E4M3",
}


class GGUFInfo:
    def __init__(self, path: Path):
        self.path = path
        self.version = 0
        self.kv: dict[str, object] = {}
        self.tensors: list[tuple[str, list[int], int]] = []  # name, dims, ggml type

    # convenience ------------------------------------------------------------
    @property
    def arch(self) -> str:
        return str(self.kv.get("general.architecture", "?"))

    @property
    def name(self) -> str:
        return str(self.kv.get("general.name", self.path.stem))

    @property
    def littlebit_keys(self) -> dict[str, object]:
        return {k: v for k, v in self.kv.items() if k.startswith("littlebit.")}

    @property
    def lb_tensors(self) -> list[tuple[str, list[int], int]]:
        return [t for t in self.tensors if ".lb_" in t[0]]

    @property
    def is_littlebit(self) -> bool:
        return bool(self.littlebit_keys or self.lb_tensors)

    @property
    def context_length(self) -> int | None:
        value = self.kv.get(f"{self.arch}.context_length")
        return int(value) if isinstance(value, int) else None

    @property
    def has_chat_template(self) -> bool:
        return "tokenizer.chat_template" in self.kv

    def type_name(self, type_id: int) -> str:
        return GGML_TYPES.get(type_id, f"type {type_id}")


def read_gguf(path: Path) -> GGUFInfo:
    """Parse the GGUF header (metadata + tensor table) without touching tensor data."""
    info = GGUFInfo(path)
    with open(path, "rb") as f:

        def read(n: int) -> bytes:
            data = f.read(n)
            if len(data) != n:
                raise Fatal(
                    f"{path.name} is truncated or not a GGUF file",
                    "The file ended inside the GGUF header.",
                    "Re-download the file; an interrupted download is the usual cause.",
                )
            return data

        def scalar(fmt: str):
            return struct.unpack(fmt, read(struct.calcsize(fmt)))[0]

        def string() -> str:
            return read(scalar("<Q")).decode("utf-8", "replace")

        def value(vtype: int):
            if vtype in GGUF_SCALARS:
                return scalar(GGUF_SCALARS[vtype])
            if vtype == STRING:
                return string()
            if vtype == ARRAY:
                etype, count = scalar("<I"), scalar("<Q")
                if etype in GGUF_SCALARS:
                    size = struct.calcsize(GGUF_SCALARS[etype])
                    if count > 64:  # vocab-sized arrays: skip, keep only the length
                        f.seek(size * count, 1)
                        return f"<array of {count}>"
                    return [scalar(GGUF_SCALARS[etype]) for _ in range(count)]
                if etype == STRING:
                    if count > 64:
                        for _ in range(count):
                            f.seek(scalar("<Q"), 1)
                        return f"<array of {count} strings>"
                    return [string() for _ in range(count)]
                return [value(etype) for _ in range(count)]
            raise Fatal(
                f"{path.name}: unknown GGUF value type {vtype}",
                "The header is corrupt or uses a newer GGUF revision than this tool knows.",
            )

        magic = read(4)
        if magic != b"GGUF":
            raise Fatal(
                f"{path.name} is not a GGUF file",
                f"Expected the magic bytes 'GGUF', found {magic!r}.",
            )
        info.version = scalar("<I")
        if info.version not in (2, 3):
            raise Fatal(
                f"{path.name} uses GGUF version {info.version}",
                "This runtime reads GGUF versions 2 and 3.",
            )
        n_tensors, n_kv = scalar("<Q"), scalar("<Q")
        for _ in range(n_kv):
            key = string()
            info.kv[key] = value(scalar("<I"))
        for _ in range(n_tensors):
            name = string()
            dims = [scalar("<Q") for _ in range(scalar("<I"))]
            ttype = scalar("<I")
            scalar("<Q")  # data offset
            info.tensors.append((name, dims, ttype))
    return info


def q1_0_type_id() -> int | None:
    """Q1_0's ggml type id, read from the pinned ggml.h (it is new and not yet stable)."""
    header = ROOT / "third_party" / "llama.cpp" / "ggml" / "include" / "ggml.h"
    try:
        m = re.search(
            r"GGML_TYPE_Q1_0\s*=\s*(\d+)",
            header.read_text(encoding="utf-8", errors="replace"),
        )
    except OSError:
        return 41  # packaged app: no source tree; 41 is Q1_0 in the pinned llama.cpp it ships
    return int(m.group(1)) if m else None


def preflight(info: GGUFInfo) -> list[str]:
    """Mirror the patched loader's checks so unsupported files fail with a clear message.

    Returns warnings; raises Fatal for files the runtime is known to refuse.
    """
    warnings: list[str] = []
    if not info.is_littlebit:
        return warnings
    lb = info.littlebit_keys
    version = lb.get("littlebit.format_version")
    if version is None:
        raise Fatal(
            "LittleBit tensors without LittleBit metadata",
            f"{info.path.name} has lb_* tensors but no 'littlebit.format_version' key, so "
            "llama.cpp would ignore the factors and fail on the missing dense weights.",
            "Re-convert the checkpoint with convert_littlebit_to_gguf.py from this repo.",
        )
    if version not in (1, 2):
        raise Fatal(
            f"unsupported LittleBit format version {version}",
            "This build understands format versions 1 and 2 only.",
            "Update littlebit-gguf (git pull) and rebuild with `littlebit-run --rebuild`.",
        )
    if info.arch not in SUPPORTED_ARCHS:
        raise Fatal(
            f"LittleBit is not supported for the '{info.arch}' architecture yet",
            f"The patched loader handles {', '.join(SUPPORTED_ARCHS)} only.",
            "Other architectures need graph support in patches/; see docs/DESIGN.md.",
        )
    experts = [n for n, _, _ in info.lb_tensors if "_exps.lb_" in n]
    if experts:
        raise Fatal(
            "mixture-of-experts LittleBit models are not supported yet",
            f"Found expert factor tensors such as '{experts[0]}'. The MoE layout is only a "
            "proposal (docs/FORMAT.md) and the loader refuses it rather than guess.",
        )
    eff = lb.get("littlebit.eff_bits")
    if not isinstance(eff, float) or not eff > 0 or eff != eff or eff == float("inf"):
        raise Fatal(
            "invalid LittleBit metadata",
            f"'littlebit.eff_bits' must be a positive finite number, found {eff!r}.",
        )
    q1 = q1_0_type_id()
    for name, dims, ttype in info.lb_tensors:
        suffix = name.rsplit(".", 1)[-1]
        if suffix in ("lb_v", "lb_u", "lb_v_r", "lb_u_r"):
            if q1 is not None and ttype != q1:
                raise Fatal(
                    f"tensor '{name}' has type {info.type_name(ttype)}, expected Q1_0",
                    "LittleBit sign factors must be stored as Q1_0.",
                    "Re-convert the checkpoint with this repo's converter.",
                )
            if dims and dims[0] % 128:
                raise Fatal(
                    f"tensor '{name}' has row length {dims[0]}, not a multiple of 128",
                    "Q1_0 rows are whole 128-bit blocks, so input widths must be multiples "
                    "of 128 (models such as SmolLM2-135M with 576-wide projections are out of scope).",
                )
    if lb.get("littlebit.residual") and not any(
        n.endswith(".lb_u_r") for n, _, _ in info.lb_tensors
    ):
        warnings.append(
            "littlebit.residual is set but no residual (lb_*_r) tensors were found"
        )
    return warnings


# ----------------------------------------------------------------------------- build


def binary(name: str) -> Path:
    return BIN_DIR / f"{name}{EXE}"


def patched_library() -> Path | None:
    """The file that holds the LittleBit loader: libllama (shared build) or the exe itself."""
    for candidate in ("llama.dll", "libllama.so", "libllama.dylib"):
        if (BIN_DIR / candidate).is_file():
            return BIN_DIR / candidate
    if binary("llama-cli").is_file():
        return binary("llama-cli")
    return None


def gpu_backend() -> str | None:
    """Name of a GPU backend compiled into the runtime, if any."""
    for name in ("cuda", "metal", "vulkan", "hip", "sycl"):
        if any(BIN_DIR.glob(f"*ggml-{name}*")):
            return name
    return None


def is_patched() -> bool:
    lib = patched_library()
    if lib is None:
        return False
    stamp = CACHE / "patched.json"
    key = f"{lib}:{lib.stat().st_size}:{lib.stat().st_mtime_ns}"
    try:
        if json.loads(stamp.read_text())["key"] == key:
            return True
    except (OSError, ValueError, KeyError):
        pass
    with open(lib, "rb") as f:
        found = PATCH_MARKER in f.read()
    if found:
        CACHE.mkdir(parents=True, exist_ok=True)
        stamp.write_text(json.dumps({"key": key}))
    return found


def find_bash() -> str:
    if not IS_WIN:
        return shutil.which("bash") or "/bin/bash"
    candidates = [shutil.which("bash")] + [
        str(Path(p) / "bin" / "bash.exe")
        for p in (
            os.environ.get("ProgramFiles", r"C:\Program Files") + r"\Git",
            str(Path.home() / "scoop/apps/git/current"),
        )
    ]
    for c in candidates:
        # System32\bash.exe is the WSL launcher, which cannot drive a Windows MSVC build
        if (
            c
            and Path(c).is_file()
            and "system32" not in c.lower()
            and "windowsapps" not in c.lower()
        ):
            return c
    git = shutil.which("git")
    if git:
        guess = Path(git).resolve().parent.parent / "bin" / "bash.exe"
        if guess.is_file():
            return str(guess)
    raise Fatal(
        "Git Bash was not found",
        "The build script is a bash script; on Windows it runs in Git for Windows' bash.",
        "Install Git for Windows (https://git-scm.com/download/win) and rerun.",
    )


def msvc_environment() -> dict[str, str]:
    """Environment of the newest Visual Studio with C++ tools (vcvars64), unless cl is on PATH."""
    env = dict(os.environ)
    if shutil.which("cl"):
        return env
    vswhere = (
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Microsoft Visual Studio/Installer/vswhere.exe"
    )
    paths: list[str] = []
    if vswhere.is_file():
        out = subprocess.run(
            [
                str(vswhere),
                "-all",
                "-products",
                "*",
                "-sort",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            capture_output=True,
            text=True,
        )
        paths = [p.strip() for p in out.stdout.splitlines() if p.strip()]
    vcvars = next(
        (
            Path(p) / "VC/Auxiliary/Build/vcvars64.bat"
            for p in paths
            if (Path(p) / "VC/Auxiliary/Build/vcvars64.bat").is_file()
        ),
        None,
    )
    if vcvars is None:
        raise Fatal(
            "no C++ compiler found",
            "Building llama.cpp on Windows needs Visual Studio (or Build Tools) with the "
            "'Desktop development with C++' workload.",
            "Install it from https://visualstudio.microsoft.com/downloads/ and rerun.",
        )
    out = subprocess.run(
        f'"{vcvars}" >nul && set', shell=True, capture_output=True, text=True
    )
    for line in out.stdout.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            env[k] = v
    return env


def ensure_venv() -> Path:
    if not VENV_PY.is_file():
        say(f"creating {ROOT / '.venv'}")
        subprocess.run([sys.executable, "-m", "venv", str(ROOT / ".venv")], check=True)
    return VENV_PY


def build(force: bool = False) -> None:
    if (
        not force
        and binary("llama-cli").is_file()
        and binary("llama-server").is_file()
        and is_patched()
    ):
        return
    if getattr(sys, "frozen", False):
        if binary("llama-server").is_file() and is_patched():
            return  # the packaged app ships the server only
        raise Fatal(
            "the app's runtime files are missing",
            f"Expected the LittleBit runtime in {BIN_DIR}.",
            "Unzip the whole LittleBit folder again; do not move LittleBit.exe out of it.",
        )
    if not (ROOT / "scripts" / "build.sh").is_file():
        raise Fatal(
            "littlebit-gguf checkout not found",
            f"Expected scripts/build.sh under {ROOT}.",
            "Set LITTLEBIT_HOME to your littlebit-gguf clone.",
        )
    say(
        "building the patched llama.cpp runtime (first run only; this takes a few minutes)"
    )
    env = msvc_environment() if IS_WIN else dict(os.environ)
    env.setdefault("LITTLEBIT_JOBS", str(max(2, (os.cpu_count() or 2) - 2)))
    if IS_WIN and "GIT_CONFIG_COUNT" not in env:
        # llama.cpp's web UI sources exceed MAX_PATH; without this the submodule checkout fails
        env.update(
            GIT_CONFIG_COUNT="1",
            GIT_CONFIG_KEY_0="core.longpaths",
            GIT_CONFIG_VALUE_0="true",
        )
    # pick a GPU backend automatically unless the user already chose
    if not any(
        k in env for k in ("LITTLEBIT_CUDA", "LITTLEBIT_METAL", "LITTLEBIT_VULKAN")
    ):
        if sys.platform == "darwin" and platform.machine() == "arm64":
            env["LITTLEBIT_METAL"] = "ON"
            say("Apple Silicon detected: enabling Metal")
        elif shutil.which("nvcc", path=env.get("PATH")):
            env["LITTLEBIT_CUDA"] = "ON"
            say("CUDA toolkit detected: enabling CUDA")
        else:
            say("no GPU toolkit found: building for CPU")
    if not shutil.which("ninja", path=env.get("PATH")):
        py = ensure_venv()
        say("installing ninja into the repo .venv")
        subprocess.run([str(py), "-m", "pip", "install", "-q", "ninja"], check=True)
        env["PATH"] = str(py.parent) + os.pathsep + env.get("PATH", "")
    bash = find_bash()
    steps = [
        [bash, "scripts/build.sh"],
        [
            "cmake",
            "--build",
            str(BUILD_DIR),
            "--parallel",
            env["LITTLEBIT_JOBS"],
            "--target",
            "llama-server",
        ],
    ]
    for step in steps:
        if subprocess.run(step, cwd=ROOT, env=env).returncode != 0:
            raise Fatal(
                "the llama.cpp build failed",
                "See the compiler output above.",
                "Rerun with `littlebit-run --rebuild` after fixing the toolchain issue.",
            )
    if not is_patched():
        raise Fatal(
            "the build finished but the LittleBit patch is missing",
            f"{patched_library()} does not contain the LittleBit loader.",
            "Delete the build directory and run `littlebit-run --rebuild`.",
        )
    say(f"runtime ready in {BIN_DIR}")


# ----------------------------------------------------------------------------- Hugging Face

HF_PATTERN = re.compile(
    r"^(?:hf://|https?://huggingface\.co/)?(?P<repo>[\w.-]+/[\w.-]+)"
    r"(?:/(?:resolve|blob)/(?P<rev>[^/]+))?(?:/(?P<file>.+?))?/?$"
)


def hf_request(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "littlebit-run"})
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        return urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise Fatal(
                "Hugging Face refused the request",
                f"{url} returned HTTP {e.code}; the model may be gated or private.",
                "Accept its terms on huggingface.co and set HF_TOKEN to an access token.",
            ) from None
        if e.code == 404:
            raise Fatal("not found on Hugging Face", url) from None
        raise Fatal(f"Hugging Face returned HTTP {e.code}", url) from None
    except urllib.error.URLError as e:
        raise Fatal(
            "could not reach Hugging Face",
            str(e.reason),
            "Check your network connection, or pass a local file.",
        ) from None


def hf_download(repo: str, rev: str, file: str, dest_dir: Path) -> Path:
    dest = dest_dir / file
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    url = f"{HF}/{repo}/resolve/{rev}/{urllib.parse.quote(file)}"
    say(f"downloading {repo}/{file}")
    with hf_request(url) as resp, open(part, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done, last = 0, 0.0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if PROGRESS:
                PROGRESS(done, total)
            if (
                sys.stderr is not None
                and sys.stderr.isatty()
                and time.time() - last > 0.2
            ):
                last = time.time()
                pct = f"{done / total:6.1%}" if total else ""
                print(
                    f"\r  {done / 1e6:8.1f} MB {pct}",
                    end="",
                    file=sys.stderr,
                    flush=True,
                )
    if sys.stderr is not None and sys.stderr.isatty():
        print(file=sys.stderr)
    part.replace(dest)
    return dest


def resolve_hf(spec: str, prefer: str | None) -> Path:
    m = HF_PATTERN.match(spec)
    if not m:
        raise Fatal(
            f"'{spec}' is neither a local path nor a Hugging Face id",
            "Use a .gguf file, a checkpoint directory, owner/repo, or owner/repo/file.gguf.",
        )
    repo, rev, file = m["repo"], m["rev"] or "main", m["file"] or prefer
    dest_dir = CACHE / "hf" / repo.replace("/", "__") / rev
    if file and "." in file.rsplit("/", 1)[-1]:
        return hf_download(repo, rev, file, dest_dir)
    with hf_request(f"{HF}/api/models/{repo}/revision/{rev}") as resp:
        meta = json.load(resp)
    files = [s["rfilename"] for s in meta.get("siblings", [])]
    folder = ""
    if file:  # a subfolder such as owner/repo/checkpoint
        folder = file.strip("/") + "/"
        files = [f for f in files if f.startswith(folder)]
        if not files:
            raise Fatal(f"{repo} has no file or folder named '{file}'")
    ggufs = [f for f in files if f.endswith(".gguf")]
    if ggufs:
        # prefer a LittleBit-looking file, then smaller embeddings (q4_k < q6_k < q8_0 < f16)
        def rank(name: str):
            low = name.lower()
            order = next(
                (
                    i
                    for i, t in enumerate(
                        ("q4_k", "q5", "q6_k", "q8_0", "f16", "bf16", "f32")
                    )
                    if t in low
                ),
                3,
            )
            return ("littlebit" not in low and "lb" not in low, order, len(name))

        choice = sorted(ggufs, key=rank)[0]
        if len(ggufs) > 1:
            say(
                f"{repo} has {len(ggufs)} GGUF files; using {choice} (pick another with --hf-file)"
            )
        return hf_download(repo, rev, choice, dest_dir)
    if folder + "config.json" in files:
        wanted = [
            f
            for f in files
            if f.endswith(
                (".json", ".safetensors", ".model", ".txt", ".jinja", ".tiktoken")
            )
            or f.endswith("model_state.pt")
        ]
        for f in wanted:
            hf_download(repo, rev, f, dest_dir)
        return dest_dir / folder if folder else dest_dir
    subdirs = sorted(
        {
            f.split("/")[0]
            for f in files
            if f.endswith("/config.json") and f.count("/") == 1
        }
    )
    if subdirs and not ggufs:
        raise Fatal(
            f"{repo} keeps its checkpoint in a subfolder",
            f"Found: {', '.join(subdirs)}.",
            f"Run `littlebit-run {repo}/{subdirs[0]}`.",
        )
    raise Fatal(
        f"{repo} has no GGUF file and no checkpoint",
        f"Files found: {', '.join(files[:12]) or 'none'}.",
    )


# ----------------------------------------------------------------------------- checkpoints


def safetensor_names(path: Path) -> list[str]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return [k for k in json.loads(f.read(n)) if k != "__metadata__"]


def checkpoint_kind(directory: Path) -> str:
    """'littlebit', 'dense' or 'unknown' for a model directory."""
    if not (directory / "config.json").is_file():
        return "unknown"
    if (directory / "littlebit_config.json").is_file() or (
        directory / "model_state.pt"
    ).is_file():
        return "littlebit"
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        names = list(
            json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
        )
    else:
        names = [
            n
            for f in sorted(directory.glob("*.safetensors"))
            for n in safetensor_names(f)
        ]
    if any(n.endswith(".U_packed") for n in names):
        return "littlebit"
    return "dense" if names else "unknown"


def ensure_converter_env() -> Path:
    py = ensure_venv()
    probe = "import torch, numpy, safetensors, transformers, yaml, sentencepiece"
    if subprocess.run([str(py), "-c", probe], capture_output=True).returncode == 0:
        return py
    say(
        "installing converter dependencies into the repo .venv (PyTorch CPU, transformers; one-time, ~1 GB)"
    )
    pip = [str(py), "-m", "pip", "install", "-q"]
    ok = (
        subprocess.run(
            pip + ["torch>=2.6", "--index-url", "https://download.pytorch.org/whl/cpu"]
        ).returncode
        == 0
    )
    ok = (
        ok
        and subprocess.run(pip + ["-r", str(ROOT / "requirements.txt")]).returncode == 0
    )
    if not ok:
        raise Fatal(
            "could not install the converter's Python dependencies",
            "pip failed; see its output above.",
        )
    return py


def convert_checkpoint(directory: Path, embd_type: str) -> Path:
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    arch = (config.get("architectures") or ["?"])[0]
    if arch not in CHECKPOINT_ARCHS:
        raise Fatal(
            f"LittleBit conversion does not support {arch} yet",
            f"The converter handles {', '.join(CHECKPOINT_ARCHS)}.",
        )
    h = hashlib.sha256(embd_type.encode())
    for f in sorted(directory.iterdir()):
        if f.is_file():
            st = f.stat()
            h.update(f"{f.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    out = (
        CACHE
        / "converted"
        / f"{directory.resolve().name}-{embd_type}-{h.hexdigest()[:12]}.gguf"
    )
    if out.is_file():
        say(f"using cached conversion {out}")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    py = ensure_converter_env()
    say(f"converting LittleBit checkpoint {directory} -> {out.name}")
    cmd = [
        str(py),
        str(ROOT / "convert_littlebit_to_gguf.py"),
        str(directory),
        "--outfile",
        str(out),
        "--embd-type",
        embd_type,
        "--binary-dir",
        str(BIN_DIR),
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    sys.stderr.write(proc.stdout)
    if proc.returncode != 0:
        tail = (proc.stderr.strip().splitlines() or ["(no output)"])[-1]
        hint = ""
        if "libggml-base" in proc.stderr or "build the CPU tools first" in proc.stderr:
            hint = "Q4_K/Q6_K need the Linux shared library; use --embd-type q8_0 or f16 on this platform."
        raise Fatal("checkpoint conversion failed", tail, hint)
    return out


# ----------------------------------------------------------------------------- run

DIAGNOSES = [
    (
        r"unsupported LittleBit format version (\d+)",
        "unsupported LittleBit format version {0}",
        "This build reads format versions 1 and 2. Update littlebit-gguf and run `littlebit-run --rebuild`.",
    ),
    (
        r"LittleBit is supported for Llama, Qwen2 and Qwen3",
        "this architecture has no LittleBit support yet",
        "The patched loader runs LittleBit only for llama, qwen2 and qwen3 models.",
    ),
    (
        r"LittleBit expert tensors are not supported: (\S+)",
        "mixture-of-experts LittleBit tensors are not supported ({0})",
        "The MoE layout is only a proposal in docs/FORMAT.md; the loader refuses it rather than guess.",
    ),
    (
        r"(invalid LittleBit (?:projection|tensor)[^\n]*)",
        "{0}",
        "The tensor shapes break the Q1_0 rules (128-multiple widths, padded ranks). Re-convert the checkpoint.",
    ),
    (
        r"missing or invalid LittleBit tensor: (\S+)",
        "missing or wrongly typed LittleBit tensor {0}",
        "The file is incomplete or was written by an incompatible converter. Re-convert it.",
    ),
    (
        r"unknown model architecture: '([^']+)'",
        "llama.cpp does not know the '{0}' architecture",
        "This pinned llama.cpp predates that model family; a newer llama.cpp is needed.",
    ),
    (
        r"invalid ggml type (\d+)",
        "the file uses tensor type {0}, which this llama.cpp does not know",
        "It was probably made by a newer llama.cpp.",
    ),
    (
        r"wrong number of tensors; expected (\d+), got (\d+)",
        "the file has {1} tensors where llama.cpp expects {0}",
        "Standard llama.cpp cannot read LittleBit files, and vice versa for broken conversions.",
    ),
    (
        r"missing tensor '([^']+)'",
        "required tensor '{0}' is missing",
        "If this is a LittleBit model, its 'littlebit.*' metadata may be missing; re-convert it.",
    ),
    (
        r"(failed to allocate|out of memory|cudaMalloc failed)",
        "ran out of memory loading the model",
        "Lower the context with -c, or offload fewer layers with --ngl.",
    ),
    (
        r"(?:couldn't bind|bind\(\) failed|Address already in use)",
        "the server port is already in use",
        "Choose another one with --port.",
    ),
]


def diagnose(log: str) -> Fatal | None:
    for pattern, title, hint in DIAGNOSES:
        m = re.search(pattern, log)
        if m:
            return Fatal(
                title.format(*m.groups()), "llama.cpp refused to load the model.", hint
            )
    return None


def run_tool(cmd: list[str], on_line=None) -> tuple[int, str]:
    """Run a llama.cpp tool with stdout/stdin on the terminal, teeing stderr for diagnosis."""
    tail: deque[str] = deque(maxlen=400)
    proc = subprocess.Popen(
        cmd, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace"
    )

    def pump():
        assert proc.stderr is not None
        for line in proc.stderr:
            tail.append(line)
            sys.stderr.write(line)
            sys.stderr.flush()
            if on_line:
                on_line(line)

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    while True:
        try:
            code = proc.wait()
            break
        except KeyboardInterrupt:
            continue  # the child got Ctrl+C too and decides how to exit
    t.join(timeout=2)
    return code, "".join(tail)


def free_port(host: str, port: int) -> int:
    for candidate in range(port, port + 50):
        with socket.socket() as s:
            try:
                s.bind((host, candidate))
                return candidate
            except OSError:
                continue
    raise Fatal(f"no free port near {port}", hint="Pass --port.")


def default_threads() -> int:
    n = os.cpu_count() or 4
    return max(1, n // 2) if n >= 4 else n  # physical cores on SMT machines


def describe(info: GGUFInfo) -> str:
    size = info.path.stat().st_size / 1e6
    lines = [
        f"{info.name}  ({info.arch}, {size:,.1f} MB, GGUF v{info.version}, {len(info.tensors)} tensors)"
    ]
    if info.is_littlebit:
        lb = info.littlebit_keys
        paths = "residual" if lb.get("littlebit.residual") else "single path"
        eff = lb.get("littlebit.eff_bits")
        eff_s = f"{eff:.2f}" if isinstance(eff, float) else "?"
        lines.append(
            f"LittleBit format v{lb.get('littlebit.format_version')}, {eff_s} bpw target, {paths}, "
            f"{len(info.lb_tensors)} factor tensors"
            + (", LittleBit-2 (ITQ)" if lb.get("littlebit.use_itq") else "")
        )
    else:
        types: dict[str, int] = {}
        for _, _, t in info.tensors:
            types[info.type_name(t)] = types.get(info.type_name(t), 0) + 1
        common = ", ".join(
            f"{k} x{v}" for k, v in sorted(types.items(), key=lambda kv: -kv[1])[:4]
        )
        lines.append(f"standard GGUF (no LittleBit factors); tensor types: {common}")
    ctx = info.context_length
    lines.append(
        f"trained context {ctx or '?'}; chat template: {'yes' if info.has_chat_template else 'no'}"
    )
    return "\n  ".join(lines)


def model_args(
    model: Path,
    info: GGUFInfo,
    ctx_size: int | None = None,
    threads: int | None = None,
    ngl: str | None = None,
) -> list[str]:
    """llama.cpp arguments shared by llama-cli and llama-server."""
    ctx = ctx_size or min(info.context_length or 4096, 4096)
    args = ["-m", str(model), "-c", str(ctx), "-t", str(threads or default_threads())]
    if ngl is not None or gpu_backend():
        args += ["-ngl", str(ngl if ngl is not None else 99)]
    return args


def server_command(
    common: list[str], host: str, port: int, extra: list[str] = ()
) -> list[str]:
    cmd = [str(binary("llama-server")), *common, "--host", host, "--port", str(port)]
    # build.sh disables llama.cpp's embedded web UI, so serve the bundled chat page
    if (ROOT / "littlebit_ui" / "index.html").is_file() and "--path" not in extra:
        cmd += ["--path", str(ROOT / "littlebit_ui")]
    return cmd + list(extra)


def resolve_model(spec: str, args) -> Path:
    path = Path(spec).expanduser()
    if path.is_file():
        return path
    if path.is_dir():
        ggufs = sorted(path.glob("*.gguf"))
        kind = checkpoint_kind(path)
        if kind == "littlebit":
            return convert_checkpoint(path, args.embd_type)
        if ggufs and kind != "littlebit":
            if len(ggufs) > 1:
                say(f"{path} holds {len(ggufs)} GGUF files; using {ggufs[0].name}")
            return ggufs[0]
        if kind == "dense":
            raise Fatal(
                f"{path} is an ordinary (non-LittleBit) Hugging Face checkpoint",
                "littlebit-run converts LittleBit checkpoints only.",
                "Convert it with third_party/llama.cpp/convert_hf_to_gguf.py, or pass a GGUF.",
            )
        raise Fatal(
            f"{path} has no GGUF file and no config.json",
            "A checkpoint directory needs config.json plus model.safetensors (or model_state.pt).",
        )
    if spec.lower().endswith(".gguf") and not HF_PATTERN.match(spec):
        raise Fatal(f"file not found: {spec}")
    if re.match(r"^[A-Za-z]:[\\/]|^[./~\\]", spec):
        raise Fatal(f"path not found: {spec}")
    resolved = resolve_hf(spec, args.hf_file)
    return resolve_model(str(resolved), args) if resolved.is_dir() else resolved


def install() -> None:
    """Put a `littlebit-run` command in ~/.local/bin and make sure that directory is on PATH."""
    target_dir = Path.home() / ".local" / "bin"
    target_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    if IS_WIN:
        shim = target_dir / "littlebit-run.cmd"
        shim.write_text(
            f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n',
            encoding="utf-8",
            newline="",
        )
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            "Environment",
            0,
            winreg.KEY_READ | winreg.KEY_WRITE,
        ) as key:
            try:
                current, kind = winreg.QueryValueEx(key, "Path")
            except FileNotFoundError:
                current, kind = "", winreg.REG_EXPAND_SZ
            entries = [e for e in current.split(";") if e]
            if not any(
                os.path.normcase(os.path.expandvars(e).rstrip("\\"))
                == os.path.normcase(str(target_dir))
                for e in entries
            ):
                winreg.SetValueEx(
                    key, "Path", 0, kind, ";".join(entries + [str(target_dir)])
                )
                say(
                    f"added {target_dir} to your user PATH (open a new terminal to pick it up)"
                )
        say(f"installed {shim}")
    else:
        script.chmod(script.stat().st_mode | 0o111)
        link = target_dir / "littlebit-run"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(script)
        say(f"installed {link} -> {script}")
        if str(target_dir) not in os.environ.get("PATH", "").split(os.pathsep):
            say(
                f"add {target_dir} to PATH, e.g. echo 'export PATH=\"$HOME/.local/bin:$PATH\"' >> ~/.bashrc"
            )


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["train"]:
        import littlebit_train

        return littlebit_train.main(argv[1:])
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1 :]
    p = argparse.ArgumentParser(
        prog="littlebit-run",
        description="Run a LittleBit or standard GGUF model with the patched llama.cpp. "
        "Builds the runtime on first use.",
        epilog="examples:\n"
        "  littlebit-run model.gguf                      chat in the terminal\n"
        "  littlebit-run model.gguf --ui                 chat in the browser\n"
        "  littlebit-run DaddyDevam/littlebit-qwen3-0.6b download from Hugging Face and run\n"
        "  littlebit-run checkpoints/littlebit           convert a LittleBit checkpoint, then run\n"
        "  littlebit-run model.gguf -p 'Once upon a time' -n 64\n"
        "  littlebit-run model.gguf --info               show what the file is and exit\n"
        "  littlebit-run model.gguf -- --temp 0.2        pass extra llama.cpp flags after --\n"
        "  littlebit-run train                           train your own LittleBit model (see train --help)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "model",
        nargs="?",
        help="GGUF file, LittleBit checkpoint dir, or Hugging Face id",
    )
    p.add_argument(
        "--ui", action="store_true", help="start llama-server and open the web chat"
    )
    p.add_argument(
        "--port", type=int, default=8080, help="server port for --ui (default 8080)"
    )
    p.add_argument(
        "--host", default="127.0.0.1", help="server host for --ui (default 127.0.0.1)"
    )
    p.add_argument(
        "--no-browser", action="store_true", help="with --ui, do not open a browser"
    )
    p.add_argument(
        "-p", "--prompt", help="one-shot completion of this prompt instead of chat"
    )
    p.add_argument(
        "-n",
        "--n-predict",
        type=int,
        default=256,
        help="tokens to generate with -p (default 256)",
    )
    p.add_argument(
        "-c", "--ctx-size", type=int, help="context size (default: min(trained, 4096))"
    )
    p.add_argument(
        "-t",
        "--threads",
        type=int,
        default=default_threads(),
        help="CPU threads (default: physical cores)",
    )
    p.add_argument(
        "--ngl",
        help="layers to offload to the GPU (default: 99 when a GPU backend was built)",
    )
    p.add_argument("--hf-file", help="which file to fetch from a Hugging Face repo")
    p.add_argument(
        "--embd-type",
        default="q4_k",
        choices=["f16", "q8_0", "q6_k", "q4_k"],
        help="embedding type when converting a checkpoint (default q4_k)",
    )
    p.add_argument(
        "--info", action="store_true", help="print what the model is and exit"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print the llama.cpp command instead of running it",
    )
    p.add_argument("--rebuild", action="store_true", help="rebuild the patched runtime")
    p.add_argument(
        "--build-only",
        action="store_true",
        help="build (if needed), verify the patch, and exit",
    )
    p.add_argument(
        "--install",
        action="store_true",
        help="put `littlebit-run` on your PATH (~/.local/bin)",
    )
    args = p.parse_args(argv)

    try:
        if args.install:
            install()
            return 0
        if args.rebuild or args.build_only:
            build(force=args.rebuild)
            if args.build_only:
                say(
                    f"patched runtime OK: {patched_library()} contains the LittleBit loader"
                )
                return 0
        if not args.model:
            p.print_help()
            return 2

        model = resolve_model(args.model, args)
        info = read_gguf(model)
        warnings = preflight(info)
        say(describe(info))
        for w in warnings:
            say(f"warning: {w}")
        if args.info:
            return 0

        if not args.dry_run:
            build()
        common = model_args(model, info, args.ctx_size, args.threads, args.ngl)

        if args.ui:
            port = free_port(args.host, args.port)
            if port != args.port:
                say(f"port {args.port} is busy; using {port}")
            cmd = server_command(common, args.host, port, extra)
            url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{port}"
            opened = threading.Event()

            def on_line(line: str):
                if not opened.is_set() and re.search(
                    r"listening on http|server is listening|all slots are idle", line
                ):
                    opened.set()
                    say(f"web chat ready at {url}  (Ctrl+C to stop)")
                    if not args.no_browser:
                        webbrowser.open(url)
        elif args.prompt is not None:
            # this llama-cli is chat-only: one prompt in, one reply out, then exit
            cmd = [
                str(binary("llama-cli")),
                *common,
                "-p",
                args.prompt,
                "-n",
                str(args.n_predict),
                "--single-turn",
                *extra,
            ]
            on_line = None
        else:
            cmd = [str(binary("llama-cli")), *common, *extra]
            on_line = None

        if args.dry_run:
            print(subprocess.list2cmdline(cmd) if IS_WIN else " ".join(map(repr, cmd)))
            return 0
        code, log = run_tool(cmd, on_line)
        if code != 0:
            problem = diagnose(log)
            if problem:
                problem.show()
                return 1
            if code in (130, -2, 3221225786):  # Ctrl+C on POSIX / Windows
                return 0
            print(f"\nllama.cpp exited with code {code}", file=sys.stderr)
        return code
    except Fatal as e:
        e.show()
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
