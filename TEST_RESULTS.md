# Test, Lint, Build & Forensics Results — PolicyGuard-4B

**Verification Timestamp:** 18 December 2026 (verified inside both `work/current/policyguard-adaptive-challenge` and isolated clean extraction of `PolicyGuard-Final-Verified.zip`)  
**Test Environment:** Windows 11, Python `3.12.16` (`.venv`), `pytest 9.2.0`, `ruff 0.17.7`, `adaption 0.21.0`, `fastapi 0.168.1`, `pydantic 2.14.4`, `zstandard 0.26.0`, `nbformat 5.11.1`, `uv` package builder. *(GPU evaluation package versions recorded in `outputs/eval/environment.txt`: `torch==2.11.0+cu130`, `transformers==5.20.2`, `peft==0.21.2`, `bitsandbytes==0.51.0`, `accelerate==1.15.0`.)*

---

## 1. Automated Verification Matrix

| Check | Command Run (Exact) | Outcome | Scope & Notes |
|---|---|---|---|
| **Full Unit, Integration & Regression Suite** | `python -m pytest -v -p no:cacheprovider` | ✅ **77 passed, 0 failed, 0 skipped** | 67 original + 10 new security/Zstd/schema/gateway/loader/diagnostic tests. Note 1 third-party `StarletteDeprecationWarning` on `httpx`. Verified both in `.venv` and clean unpacked ZIP + simulated Kaggle Cell 1/2 subset (without `adaption` or `nbformat`: **73 passed, 0 failed**, skipping only `test_package.py` when `nbformat` is absent as designed). |
| **Static Linter** | `ruff check src scripts tests` | ✅ **All checks passed (0 errors)** | Covers all **31 `.py` files** (`19` `src/`, `2` `scripts/`, `10` `tests/`) after final edit. |
| **Code Formatting** | `ruff format --check src scripts tests` | ✅ **Clean (`31/31` ZIP, `33` dev tree)** | Clean ZIP reports `31 files already formatted` (`31` `.py` files); local git working tree reports `33` due to gitignored `scripts/ralph/{CLAUDE,prompt}.md` excluded from the ZIP. |
| **Bytecode Compilation** | `python -m compileall -q src scripts tests` | ✅ **Exit code 0** | Python `3.12.16` compilation clean across all 31 `.py` files. |
| **Deterministic Dataset Regeneration** | `python -m src.data_gen.generate_dataset --seed 42 --output-dir <tmp>` | ✅ **0 byte mismatches** | All **8** files in `data/` (`7` `.jsonl` covering `3,920` unique scenarios + `3,100` upload subset + `dataset_manifest.json`) bit-for-bit identical to frozen `data/`. |
| **Adaption Upload Preflight** | `python -m src.adaption_pipeline.upload_and_adapt` | ✅ **Exit code 0** | Verified `3,100` `prompt`/`completion` training pairs and SHA-256 against manifest offline; zero network calls. |
| **AutoScientist Preview** | `python -m src.adaption_pipeline.run_autoscientist --dataset-id preview` | ✅ **Exit code 0** | Validated offline preview JSON & idempotency key without API key or credit consumption. |
| **Saved Benchmark Replay (`compare.py`)** | `python -m src.eval.compare --eval-dir <tmp_copy> --data-dir data` | ✅ **Byte-identical JSON & MD** | Independently rescored all `1,200` held-out (`400 × 3` modes) + `360` counterfactual predictions; 0 mismatches vs frozen summaries and reports. |
| **Notebook Schema Validation** | `nbformat.read('notebooks/kaggle_t4_reproducible_eval.ipynb', as_version=4)` | ✅ **Valid nbformat 4 (4 cells)** | Structural & syntax valid (`tests/test_package.py` passes); Kaggle T4 execution evidenced separately by downloaded logs (`4835.9s` / `6107.7s` / `5363.6s`). |
| **Release Staging Smoke** | `python scripts/publish_hf_and_kaggle.py --adapter-dir checkpoints/best_adapter ...` | ✅ **Exit code 0 (isolated temp copy)** | Staged HF card (`6,408 B`, `70.00%` metrics rendered) + Kaggle metadata offline without uploading. |
| **Clean Wheel Packaging** | `uv build --wheel` | ✅ **Exit code 0** | Built `policyguard_adaptive_challenge-0.4.0-py3-none-any.whl` (`71,407 B`, `24` entries incl. `LICENSE`). *(Uses `uv` since standalone `build` module is not in `.venv`.)* |
| **Clean Unpacked ZIP Verification** | Extracted `PolicyGuard-Final-Verified.zip` → isolated `uv venv` → `pip install .[dev]` + full checks | ✅ **All checks passed** | Verified `SHA256SUMS` (`114/114`), `77/77` `pytest`, Ruff, `compileall`, `upload_and_adapt`, `preview`, `compare`, and `generate_dataset --seed 42`. |

---

## 2. Independent Dataset Forensic Verification (`3,920` Unique Rows)

Programmatic checks executed directly on all JSONL files (excluding the `train_adaption_upload.jsonl` `3,100`-row projection of `train_core.jsonl`):
- **Row Counts Verified:** `train_core` (`3,100` = `2,400` seed `42` + `700` seed `4201`), `train_adaption_upload` (`3,100`), `dev_val` (`300`), `test_id` (`150`), `test_ood` (`150`), `test_adversarial` (`100`), `test_counterfactual` (`120` = `60` pairs).
- **Schema & Independent Rule Consistency:** `0` invalid JSON lines, `0` oracle/ground-truth mismatches, `0` unsupported `CHECKS:` citations. *(Consistency check against domain manifests and `PolicyDecision` schema; no external human annotation was performed.)*
- **Zero Contamination / Overlap:** `0` exact duplicates across splits, `0` digit-normalized overlaps, `0` 6/7/8-word n-gram overlaps between `train_core` and any held-out `test_*` split, max character 5-gram Jaccard similarity `< 0.35`, and strict domain separation (`6` ID domains vs `3` OOD domains; `test_adversarial` spans all `9`).
- **Zero PII Check:** Pattern scans confirmed synthetic templates (`TXN-xxxxxx`, `IAM-xxxxx`, etc.) contain no real personal credentials, phone numbers, emails, or PII.

---

## 3. Checks Explicitly Not Executed (Limitations)

- **Standalone Static Type Checker (`mypy` / `pyright`):** Neither binary is installed in `work/.venv`; static type safety relies on Pydantic v2 strict runtime models (`PolicyDecision`, `ToolCall`, `ScenarioSpec`), Ruff static checks, and 77 tests.
- **Fresh Local GPU Logit / Forward Comparison (`torch`/`transformers`/`peft`):** The local workstation has no CUDA GPU and `.venv` omits heavy GPU packages; adapter tensor integrity (`256` `F32` tensors, 0 NaNs/zeros) and genuine Kaggle T4 model outputs (`1,560` rows) were verified directly, rather than executing new local inference.
