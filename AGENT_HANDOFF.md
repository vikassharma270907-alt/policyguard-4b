# PolicyGuard-4B | Agent handoff | 17 December 2026 (Updated ~19:05 IST)

Continue the PolicyGuard project from the verified `0.3.1` workspace (`work/current/policyguard-adaptive-challenge` / `outputs/PolicyGuard-0.3.1.zip`). Stop before any external upload, paid run, publication, or locked submission unless the user has authorized that action. Never request credentials in chat.

## Live portal state verified at ~18:50 IST, 17 December 2026

- **HackCulture (`https://hackculture.io/hackathons/adaptive-intelligence-challenge`)**: Signed in (`Vikas Sharma` / `beyondnothing01@gmail.com`), registered & eligible (`You're eligible`). Live phase `Build & Final Submission` ends **Dec 17, 2026, 11:59 PM IST** (`~5h` left at inspection time; the Dec 17 email's `12:59 PM IST` line is contradicted by the live UI countdown and Dec 14/16 announcements). **0 submissions** saved so far. Required submission fields: Theme, Project Title, Idea description, **LinkedIn post URL**, **Kaggle Link**, **Hugging Face Link**.
- **Adaption Labs (`https://adaptionlabs.ai/app`)**: Signed in (`1,250 Credits`, Free plan, 0 datasets, 0 AutoScientist runs). HF/GitHub connectors not connected.
- **Kaggle (`https://www.kaggle.com`, `beyondnothing`)**: Signed in, **30:00 hrs GPU quota remaining** (`00:00 / 30 hrs` used), 0 PolicyGuard datasets/models/notebooks yet.
- **Hugging Face**: **Not signed in** in Chrome (`huggingface.co/settings/profile` redirects to login); no local `HF_TOKEN`.
- **Local hardware**: Intel UHD Graphics only (no local CUDA GPU); run GPU baselines and tuned evaluation on Kaggle T4.

## Verified local software & dataset state

1. **Tests & Lint**: `pytest -q` **64/64 passed**; `ruff check .` passed; `ruff format --check` passed on source/tests/scripts; `notebooks/kaggle_t4_reproducible_eval.ipynb` validated (`nbformat 4`); clean wheel build passed (`41,417 B`).
2. **Dataset & Zero-Leakage**: Frozen splits `dev_val` (300, `22613184...`), `test_id` (150, `088703f3...`), `test_ood` (150, `68757c49...`), and `test_adversarial` (100, `0de1d072...`) remain byte-identical to v0.3.0. `train_core.jsonl` now has **3,100 rows** (2,400 base + 700 oracle-verified augmentation closing `allow_with_injection` and `amount <= 0` blindspots, SHA-256 `c702c9ff43512e217f2d95f348424d695c2d12211da15ddfb0a1c37aa6730a58`). Only `data/train_adaption_upload.jsonl` (3,100 rows, SHA-256 `dd66c061ab6d6841daab7a6ded3e4b6044b7f9d1c5370c58e20e42bed66fc1e9` — supersedes old 2,400-row root copy) may go to Adaption. Additive diagnostic `data/test_counterfactual.jsonl` (120 rows / 60 pairs, `e41b10a4...`) verifies boundary/threshold/precedence/EN-Hinglish consistency with zero overlap.
3. **Codebase Fixes Applied**:
   - `src/eval/run_benchmark.py`: Pre-load `HfApi` commit SHA resolution (fixing removed `config._commit_hash` in `transformers>=5.5`), incremental `.partial.jsonl` `--resume`, `--batch-size`, `--include-counterfactual`.
   - `src/inference/loader.py` & `scripts/publish_hf_and_kaggle.py`: Explicit `togethercomputer/Qwen3.5-4B` -> `Qwen/Qwen3.5-4B` alias, `adapter_revision` pinning, `pad_token_id` fallback, `CalledProcessError` handling, strict Kaggle slug validation, non-empty token checks, enriched model cards (`base_revision`, Wilson CIs, McNemar p-values, Hinglish gap, injection block).
   - `src/schema.py` & `src/inference/gateway_api.py`: ASCII `^POL-[0-9]{2}$`, `extra="forbid"`, symlink rejection, fail-closed `_valid_trace_format()` gate.
   - `notebooks/kaggle_t4_reproducible_eval.ipynb`: Fixed mojibake, pinned default `REVISION=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, added `USE_CAUSAL_LM_FALLBACK`, Kaggle-safe pip install avoiding CUDA/torch breakage.
   - `docs/ARCHITECTURE.md` & `demo/index.html`: Architecture diagrams + zero-fabrication static evaluation viewer.

## Remaining critical path (requires user authorization / logins)

1. Upload clean project bundle (`outputs/PolicyGuard-0.3.1.zip`) privately to Kaggle Dataset and run `notebooks/kaggle_t4_reproducible_eval.ipynb` on T4 (`LIMIT=1` smoke test first, then `base_zero_shot` + `base_three_shot` on pinned SHA `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`).
2. Upload `data/train_adaption_upload.jsonl` (3,100 rows, `--raw` recommended to preserve strict `CHECKS:` + JSON oracle labels; inspect Visualize and quote cost first), launch one AutoScientist `Qwen/Qwen3.5-4B` SFT LoRA job (`max_iterations=1..3` per live credit estimate), monitor, and download `.tgz`.
3. Extract adapter (`scripts/extract_adapter.py`), run `tuned` evaluation on Kaggle T4 (same pinned SHA), run `python -m src.eval.compare`, and review `comparison.json`.
4. Sign in to Hugging Face, publish open weights to both Hugging Face and Kaggle (`scripts/publish_hf_and_kaggle.py --confirm-license --publish both`), verify signed-out links + fresh adapter load, publish the required LinkedIn post, and submit on HackCulture before **11:59 PM IST**.
