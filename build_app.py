#!/usr/bin/env python3
"""Build the LittleBit desktop app in one step.

    python build_app.py            # -> dist/LittleBit/LittleBit.exe and dist/LittleBit-Windows.zip

What it does:
  1. builds a *portable* patched llama.cpp (AVX2 baseline instead of this CPU's exact
     instruction set, so the app runs on other PCs) into build/app-runtime,
  2. copies llama-server, its DLLs and the Microsoft C++/OpenMP runtime DLLs into a staging folder,
  3. draws the app icon,
  4. packages app/littlebit_app.py with PyInstaller (windowed, no console),
  5. writes a short READ ME and zips everything into dist/LittleBit-Windows.zip.

Needs: Windows, Visual Studio (or Build Tools) with C++, Git for Windows, Python 3.10+.
PyInstaller and ninja are installed into the repo's .venv automatically.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import littlebit_run as lr  # noqa: E402

RUNTIME_BUILD = ROOT / "build" / "app-runtime"
STAGE = ROOT / "build" / "app-stage"
WORK = ROOT / "build" / "pyinstaller"
DIST = ROOT / "dist"
APP_NAME = "LittleBit"
# DLLs of tools the app does not ship
SKIP = {
    "llama-bench-impl.dll",
    "llama-cli-impl.dll",
    "llama-perplexity-impl.dll",
    "llama-quantize-impl.dll",
}

README = """LittleBit - private AI chat on your computer
=============================================

1. Double-click LittleBit.exe.
2. Pick a model and press Start. The first time, the model is downloaded
   (100 MB to 1 GB). After that it works offline.
3. The chat opens in your web browser. Keep the LittleBit window open while you chat;
   close it (or press Stop) when you are done.

Nothing you type leaves this computer. Models are stored in
%USERPROFILE%\\.cache\\littlebit-run  - delete that folder to free the space.

"Open a model file..." accepts any .gguf model, including LittleBit models.

If Windows shows "Windows protected your PC", choose "More info" then "Run anyway":
the app is not code-signed.

Needs a 64-bit PC with a CPU from about 2015 or later (AVX2).
"""


def step(msg: str) -> None:
    print(f"\n==> {msg}", flush=True)


def run(cmd: list[str], **kw) -> None:
    if subprocess.run(cmd, **kw).returncode != 0:
        sys.exit(f"build_app: command failed: {subprocess.list2cmdline(cmd)}")


def build_runtime() -> Path:
    step("building the portable LittleBit runtime (first time: a few minutes)")
    env = lr.msvc_environment()
    env.update(
        LITTLEBIT_BUILD_DIR=str(RUNTIME_BUILD),
        LITTLEBIT_NATIVE="OFF",  # AVX2/FMA/F16C baseline: runs on other PCs, not just this one
        LITTLEBIT_JOBS=env.get(
            "LITTLEBIT_JOBS", str(max(2, (os.cpu_count() or 2) - 2))
        ),
        GIT_CONFIG_COUNT="1",
        GIT_CONFIG_KEY_0="core.longpaths",
        GIT_CONFIG_VALUE_0="true",
    )
    for key in ("LITTLEBIT_CUDA", "LITTLEBIT_METAL", "LITTLEBIT_VULKAN"):
        env.pop(
            key, None
        )  # a GPU build would need the same GPU toolkit runtime on every user's PC
    py = lr.ensure_venv()
    if not shutil.which("ninja", path=env.get("PATH")):
        run([str(py), "-m", "pip", "install", "-q", "ninja"])
    env["PATH"] = str(py.parent) + os.pathsep + env.get("PATH", "")
    run([lr.find_bash(), "scripts/build.sh"], cwd=ROOT, env=env)
    run(
        [
            "cmake",
            "--build",
            str(RUNTIME_BUILD),
            "--parallel",
            env["LITTLEBIT_JOBS"],
            "--target",
            "llama-server",
        ],
        cwd=ROOT,
        env=env,
    )
    bin_dir = RUNTIME_BUILD / "bin"
    if lr.PATCH_MARKER not in (bin_dir / "llama.dll").read_bytes():
        sys.exit("build_app: llama.dll does not contain the LittleBit loader")
    return bin_dir


def vc_redist_dlls() -> list[Path]:
    """vcruntime/msvcp/OpenMP DLLs, so users need no Visual C++ Redistributable installed."""
    vswhere = (
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Microsoft Visual Studio/Installer/vswhere.exe"
    )
    out = subprocess.run(
        [str(vswhere), "-all", "-products", "*", "-property", "installationPath"],
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    roots = [Path(p.strip()) for p in out if p.strip()]
    for root in roots:
        redist = sorted(
            (root / "VC" / "Redist" / "MSVC").glob("14.*/x64"), reverse=True
        )
        for x64 in redist:
            dlls = [
                *x64.glob("Microsoft.VC14*.CRT/*.dll"),
                *x64.glob("Microsoft.VC14*.OpenMP/*.dll"),
            ]
            if any(d.name == "vcomp140.dll" for d in dlls):
                return dlls
    print(
        "warning: Visual C++ redistributable DLLs not found; users may need the VC++ Redistributable"
    )
    return []


def stage(bin_dir: Path) -> None:
    step("staging runtime files")
    shutil.rmtree(STAGE, ignore_errors=True)
    runtime = STAGE / "runtime" / "bin"
    runtime.mkdir(parents=True)
    shutil.copy2(bin_dir / "llama-server.exe", runtime)
    for dll in bin_dir.glob("*.dll"):
        if dll.name not in SKIP:
            shutil.copy2(dll, runtime)
    for dll in vc_redist_dlls():
        shutil.copy2(dll, runtime)
    shutil.copytree(ROOT / "littlebit_ui", STAGE / "littlebit_ui")
    write_icon(STAGE / "littlebit.ico")
    print(
        f"   {sum(f.stat().st_size for f in STAGE.rglob('*') if f.is_file()) / 1e6:.1f} MB staged"
    )


def write_icon(path: Path) -> None:
    """A 256x256 PNG-in-ICO: a blue tile with a 4x4 pattern of 'bits'."""
    size, cells, pad, gap = 256, 4, 40, 10
    bits = [1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1]
    cell = (size - 2 * pad - (cells - 1) * gap) // cells
    rows = []
    for y in range(size):
        row = bytearray([0])  # PNG filter type
        for x in range(size):
            # rounded tile
            r, cx, cy = 48, min(max(x, 48), size - 49), min(max(y, 48), size - 49)
            inside = (x - cx) ** 2 + (y - cy) ** 2 <= r * r
            px = (0, 0, 0, 0)
            if inside:
                px = (47, 111, 237, 255)
                gx, gy = x - pad, y - pad
                if 0 <= gx < size - 2 * pad and 0 <= gy < size - 2 * pad:
                    i, j = gx // (cell + gap), gy // (cell + gap)
                    if (
                        i < cells
                        and j < cells
                        and gx % (cell + gap) < cell
                        and gy % (cell + gap) < cell
                    ):
                        px = (
                            (255, 255, 255, 255)
                            if bits[j * cells + i]
                            else (120, 160, 245, 255)
                        )
            row += bytes(px)
        rows.append(bytes(row))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"".join(rows), 9))
        + chunk(b"IEND", b"")
    )
    header = struct.pack("<HHH", 0, 1, 1) + struct.pack(
        "<BBBBHHII", 0, 0, 0, 0, 1, 32, len(png), 22
    )
    path.write_bytes(header + png)


def package() -> Path:
    step("packaging with PyInstaller")
    py = lr.ensure_venv()
    if (
        subprocess.run(
            [str(py), "-c", "import PyInstaller"], capture_output=True
        ).returncode
        != 0
    ):
        run([str(py), "-m", "pip", "install", "-q", "pyinstaller"])
    sep = os.pathsep
    run(
        [
            str(py),
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--windowed",
            "--onedir",
            "--name",
            APP_NAME,
            "--icon",
            str(STAGE / "littlebit.ico"),
            "--paths",
            str(ROOT),
            "--add-data",
            f"{STAGE / 'runtime'}{sep}runtime",
            "--add-data",
            f"{STAGE / 'littlebit_ui'}{sep}littlebit_ui",
            "--add-data",
            f"{STAGE / 'littlebit.ico'}{sep}.",
            "--distpath",
            str(DIST),
            "--workpath",
            str(WORK),
            "--specpath",
            str(WORK),
            str(ROOT / "app" / "littlebit_app.py"),
        ],
        cwd=ROOT,
    )
    app_dir = DIST / APP_NAME
    (app_dir / "READ ME.txt").write_text(
        README.replace("\n", "\r\n"), encoding="utf-8", newline=""
    )
    return app_dir


def make_zip(app_dir: Path) -> Path:
    step("zipping")
    target = DIST / f"{APP_NAME}-Windows.zip"
    target.unlink(missing_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(app_dir.rglob("*")):
            if f.is_file():
                z.write(f, Path(APP_NAME) / f.relative_to(app_dir))
    return target


def main() -> None:
    if not lr.IS_WIN:
        sys.exit(
            "build_app.py currently packages the Windows app only. "
            "On Linux/macOS use `python littlebit_run.py --install` for the command-line runner."
        )
    try:
        bin_dir = build_runtime()
        stage(bin_dir)
        app_dir = package()
        archive = make_zip(app_dir)
    except lr.Fatal as e:
        e.show()
        sys.exit(1)
    step("done")
    print(f"   app:     {app_dir / (APP_NAME + '.exe')}")
    print(f"   share:   {archive}  ({archive.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
