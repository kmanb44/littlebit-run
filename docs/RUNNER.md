# littlebit-run and the LittleBit app

## Desktop app (Windows)

```powershell
python build_app.py
```

This produces `dist/LittleBit/LittleBit.exe` and `dist/LittleBit-Windows.zip` (about 25 MB). It needs Visual Studio with C++ and Git for Windows on the build machine only. Users unzip it and double-click `LittleBit.exe`, pick a model, and press **Start**; the chat opens in their browser. They need no Python, compiler or Visual C++ Redistributable. The runtime is built with an AVX2 baseline (not tuned to the build machine's CPU), CPU only, so it runs on any 64-bit PC from about 2015 on.

`LittleBit.exe --selftest model.gguf` runs Start → one chat message → Stop without showing a window and writes the result to `%USERPROFILE%\.cache\littlebit-run\selftest.txt`.

## Train your own LittleBit model

```powershell
littlebit-run train                     # quick: ~2M tokens, ~50 min on an RTX 3060 Ti
littlebit-run train --preset standard   # ~10M tokens, ~4 h
littlebit-run train --preset full       # 100M tokens (the published recipe), ~1.5 days, resumable
littlebit-run train --minutes 60        # train for an hour; rerun the same command to continue
```

This runs the repo's quantization-aware trainer (`train/train_qat.py`). The original Qwen3-0.6B teaches a 0.55-bit LittleBit-2 copy through distillation (KL on the outputs plus hidden-state matching). The untrained initialization is unusable (perplexity in the millions); training is what makes the model work. Requirements: an NVIDIA GPU with 8 GB, and about 5 GB of disk for the CUDA PyTorch environment (`.venv-train`, created on first use) plus the model and data downloads.

- Sessions run up to 11 hours each and chain automatically; Ctrl+C keeps the last 30-minute save. Runs live in `%USERPROFILE%\.cache\littlebit-run\train\<name>`.
- `--seq-len` defaults to 1024 so training fits in 8 GB; the published run used 2048 on 16 GB GPUs.
- When the budget is reached, the checkpoint is converted to GGUF (Q4_K embeddings by default, about 131 MB) and the original and LittleBit perplexities are printed side by side.
- Only Qwen3-0.6B is supported: the trainer is pinned to that model and revision.

## Command line

A zero-config launcher for the patched llama.cpp in this repo. It uses only the Python standard library.

```sh
python littlebit_run.py --install       # once: puts `littlebit-run` in ~/.local/bin (and on PATH on Windows)
littlebit-run DaddyDevam/littlebit-qwen3-0.6b          # download a LittleBit GGUF and chat in the terminal
littlebit-run DaddyDevam/littlebit-qwen3-0.6b --ui     # same, in a browser chat at http://localhost:8080
```

## What it accepts

| Input | What happens |
| --- | --- |
| `model.gguf` with `littlebit.*` keys / `lb_*` tensors | Header is checked against the loader's rules, then the model runs |
| standard `model.gguf` | Runs through the same patched binary (no LittleBit keys needed) |
| LittleBit checkpoint directory (`config.json` + `littlebit_config.json` or `U_packed` tensors) | Converted once with `convert_littlebit_to_gguf.py` (cached in `~/.cache/littlebit-run/converted`), then run |
| `owner/repo`, `owner/repo/file.gguf`, `owner/repo/subfolder`, `hf://…`, `https://huggingface.co/…` | Downloaded to `~/.cache/littlebit-run/hf`, then handled as above. `HF_TOKEN` is used for gated repos |

## Behaviour

- **First run builds the runtime.** If `build/bin/llama-cli` / `llama-server` are missing or lack the LittleBit loader, it runs `scripts/build.sh` and then builds `llama-server`. On Windows it finds Visual Studio's `vcvars64.bat` through `vswhere`, uses Git Bash, installs `ninja` into `.venv` when needed, and enables `core.longpaths` for the llama.cpp checkout. It turns on Metal on Apple Silicon and CUDA when `nvcc` is on PATH. Otherwise it builds for the CPU. GPU builds are [untested by this project](../README.md#gpu-builds-untested-here); set `LITTLEBIT_CUDA=OFF` before the first build to get a CPU build on any machine.
- **Patch check.** The runtime counts as patched only when `llama.dll` / `libllama.*` contains `littlebit.format_version`.
- **Defaults.** Context is `min(trained, 4096)` and threads are half the logical CPUs. `-ngl 99` is passed only when a GPU backend was built. The model's chat template is used through llama.cpp's jinja engine.
- **`--ui`** starts `llama-server` and serves `littlebit_ui/index.html`, because `build.sh` turns off llama.cpp's embedded web UI. It picks the next free port if 8080 is busy and opens the browser once the server is listening.
- **Diagnostics.** Unsupported format versions, architectures other than llama/qwen2/qwen3, MoE expert factors, non-Q1_0 factors, widths that are not multiples of 128, truncated and non-GGUF files are all reported before launch in plain language. If llama.cpp itself fails, its log is matched against known errors and summarised.

Other flags: `-p/--prompt` (one-shot), `-c`, `-t`, `--ngl`, `--hf-file`, `--embd-type` (conversion), `--info`, `--dry-run`, `--rebuild`, `--build-only`. Anything after `--` goes straight to llama.cpp.
