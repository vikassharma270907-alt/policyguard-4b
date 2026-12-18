# Environment & Dependency Specification — PolicyGuard-4B

## 1. Core Python Compatibility & Package Extras (`pyproject.toml`)

- **Package:** `policyguard-adaptive-challenge==0.4.0`
- **Python Required:** `>=3.11` (verified on Python `3.12.16` locally; Kaggle T4 log ran Python `3.13` image)
- **License:** `Apache-2.0` (`LICENSE`)

| Group | Packages | Purpose |
|---|---|---|
| **Core (`dependencies`)** | `pydantic>=2.6.0`, `fastapi>=0.110.0`, `uvicorn>=0.29.0`, `python-dotenv>=1.0.0`, `zstandard>=0.23.0` | Data schema validation, deterministic oracle/scorer, bounded Zstd checkpoint extraction, advisory HTTP API |
| **`[train]`** | `adaption==0.21.0`, `huggingface_hub>=1.5,<2`, `kaggle>=2,<3` | Adaption dataset upload, AutoScientist LoRA orchestration, HF/Kaggle publishing |
| **`[inference]`** | `torch>=2.6`, `transformers>=5.5,<6`, `peft>=0.19,<1`, `safetensors>=0.4.3`, `accelerate>=1.5`, `bitsandbytes>=0.46`, `huggingface_hub>=1.5,<2` | Qwen3.5-4B 4-bit NF4 base loading, key normalization, batched GPU benchmark inference |
| **`[dev]` / `[test]`** | `pytest>=8.0.0`, `httpx>=0.27.0`, `nbformat>=5.10`, `adaption==0.21.0`, `ruff>=0.11` | Offline test suite (`77` tests), notebook validation, linting/formatting |

---

## 2. Verified Environments

### A. Local Offline Audit & Verification Workstation (Windows CPU)
- **OS / Hardware:** Windows 11, Intel UHD Graphics (no CUDA GPU)
- **Python:** `3.12.16` (`.venv`)
- **Pinned Exact Packages:** Recorded in [`requirements-lock.txt`](requirements-lock.txt) (`adaption==0.21.0`, `fastapi==0.168.1`, `pydantic==2.14.4`, `pytest==9.2.0`, `ruff==0.17.7`, `zstandard==0.26.0`, `huggingface-hub==1.33.0`, `kaggle==2.2.5`, `nbformat==5.11.1`, `uvicorn==0.58.0`)

### B. Kaggle Tesla T4 GPU Evaluation Environment (Frozen Snapshot in `outputs/eval/environment.txt`)
- **Hardware:** NVIDIA Tesla T4 GPU (`15 GiB` VRAM class), 4-bit NF4 quantization (`bitsandbytes`)
- **Verified Packages from `outputs/eval/environment.txt`:**
  - `torch==2.11.0+cu130`
  - `transformers==5.20.2`
  - `peft==0.21.2`
  - `bitsandbytes==0.51.0`
  - `accelerate==1.15.0`
  - `pydantic==2.14.1`
  - `fastapi==0.141.1`
- **Pinned Evaluation Base Revision:** `Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`

---

## 3. Clean Setup Commands

```sh
python -m pip install -e ".[dev]"
# For offline pinned parity with audit environment:
# python -m pip install -r requirements-lock.txt

# On CUDA GPU machine / Kaggle T4:
python -m pip install --no-deps -e .
python -m pip install "zstandard>=0.23.0" "transformers>=5.5,<6" "peft>=0.19,<1" "accelerate>=1.5" "bitsandbytes>=0.46" "huggingface_hub>=1.5,<2"
```
