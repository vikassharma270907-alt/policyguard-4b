# Full End-to-End Audit Report — PolicyGuard-4B

**Project:** PolicyGuard-4B — Bilingual Enterprise Tool-Call & Policy Governance Compiler (`Qwen/Qwen3.5-4B` LoRA)  
**Challenge:** [Adaptive Intelligence Challenge (Adaption × HackCulture)](https://hackculture.io/hackathons/adaptive-intelligence-challenge)  
**Audit Date:** 18 December 2026 (Post-Submission Technical, Security, Independent Adversarial Review & Judging Audit)  
**Workspace Audited:** `work/current/policyguard-adaptive-challenge` (`0.4.0`: **130** non-cache, non-`release-*` workspace files; **116** clean files in `PolicyGuard-Final-Verified.zip`; **31** `.py` files verified by Ruff)

---

## 1. Executive Dashboard

| Category | Status | Evidence | Remaining Issues |
|---|---|---|---|
| **Hackathon compliance** | 🟡 PARTIALLY VERIFIED | Registration (`1a255276aa44945b`), student eligibility (`1a2467ee48e1260a`), Dec 19 extended deadline (`1a2851395320313c`), locked submission receipt `6b24ccae8773716018be8bec` (`Dec 18 11:33:52 AM IST`), AutoScientist run, Visualize chart, live HF/Kaggle/GitHub/LinkedIn HTTP 200. | Adaptive Data used `--raw` (`ingestion_mode="passthrough"`, `"hasn't been adapted yet"`); Visualize chart renders 4 of 6 domains (`2,067/3,100`); remote HF Dataset card 404. |
| **Dataset integrity** | ✅ VERIFIED PASS | Independent programmatic audit of all `3,920` unique rows (`3,100` train + `300` dev + `400` test + `120` CF) confirmed 0 oracle/schema errors, 0 PII hits, 0 exact/digit-norm/8-word overlap, char-5-gram Jaccard `< 0.35`, and 100% SHA-256 deterministic `seed=42` regen across all `8` files in `data/`. | Built from seeded synthetic domain templates (`seeds 42/4201/4202`), limiting linguistic variety vs real production traffic. |
| **Code quality** | ✅ VERIFIED PASS | `77/77` tests passed (`0` failed, `0` skipped) in both `.venv` and isolated unpacked ZIP + `73/73` Kaggle subset check; `ruff check` 0 errors, `ruff format --check` `31/31` clean, `compileall` clean, wheel built (`71,407 B`). | Standalone `mypy`/`pyright` not installed in offline `.venv`. |
| **Training pipeline** | ✅ VERIFIED PASS | `upload_and_adapt.py` (`3,100`-row SHA-256 preflight) & `run_autoscientist.py` SDK signatures verified against `adaption==0.21.0`; conflicting flags, `--raw`+`--adapt` guard, and `wait_for_completion` failure checks added & tested. | `prompt`/`completion` training upload vs `apply_chat_template(..., enable_thinking=False)` eval format contributes to format drift on escalations. |
| **Actual training** | ✅ VERIFIED PASS | Live Adaption API & `autoscientist_summary.json`: Experiment `ea1e5cf5-29c7-493c-bdfc-da5e61208d6f` / Finetune Job `cd2eee5c-430a-4246-8706-9c26bd35c5bc` succeeded (2 iterations, `46m 31.7s`, `best_win_rate=0.5612`, `lora_r=32`, `alpha=64`, `lr=1e-4`, 4 epochs, 88 steps, loss `0.8218 -> 4.61e-5`, eval `4.415e-3 -> 7.936e-5`, `0` NaN batches, `0` credits billed). | `save_steps=0` / `best_model_checkpoint=null` saved final step 88 weights; minor step 88 eval loss uptick (`7.80e-5 -> 7.94e-5`) and training on `togethercomputer/Qwen3.5-4B` alias without public commit hash. |
| **Model checkpoints** | 🟡 PARTIALLY VERIFIED | `adapter_model.safetensors` (`169,907,160 B`, `256` `F32` / `128` LoRA A/B pairs, 0 NaNs/zeros) & `adapter_config.json` (`10,269 B`) verified byte-identical across Zstd `.tgz`, `checkpoints/best_adapter`, HF, and Kaggle. | No local CUDA GPU or cached base weights to execute a fresh local base-vs-adapter logit diff (`loader.py` & real Kaggle outputs prove adapter activity externally). |
| **Benchmark accuracy** | ✅ VERIFIED PASS | Full independent replay of `1,200` held-out (`400 × 3`) + `360` CF Kaggle T4 predictions matches `comparison.json` byte-for-byte: Pass-All `3.00% -> 57.75% -> 74.00%`, Macro F1 `83.15%`, OOD `+12.67 pp` (`p=0.0248`), Adversarial `+35.00 pp` (`p=2.06e-6`), EN/HI parity `+0.40 pp`. | `1/107` OOD unauthorized allow (`test_ood_0034`); `95/400` `schema_parse` (`70` flattened `ESCALATE_APPROVAL`, `24` invalid `CHECKS:` lines [`22` 2-bullet, `2` 1-bullet], `1` loop); `test_id` vs 3-shot not sig (`p=0.2284`); strict brace sensitivity (`37/400` 3-shot). |
| **Security** | ✅ VERIFIED PASS *(Advisory Scope)* | Fixed Zstd bomb cap, symlink overwrite in `extract_adapter.py`, Gateway raw-body `32 KiB` & duplicate-key JSON smuggling, spoofed Hub slug bypass in `loader.py`, non-finite/bool validation in `schema.py`, demo prototype-pollution guard. Zero secrets in git/archives. | Must remain strictly advisory: model alone hallucinated `raw_materials` on `test_ood_0034`. Trusted application code must enforce RBAC/limits. |
| **Reproducibility** | 🟡 PARTIALLY VERIFIED | Clean isolated wheel build, editable `0.4.0` install, `requirements-lock.txt`, `ENVIRONMENT_SPEC.md`, `seed=42` bit-exact data regen, valid `nbformat 4` Kaggle notebook (with logged T4 runs), and final verified archive isolation test (`114/114` SHA-256). | Kaggle training notebooks/staging datasets are private; fresh T4 re-run requires GPU compute; `togethercomputer/Qwen3.5-4B` training revision not logged cleanly. |
| **Hugging Face** | 🟡 PARTIALLY VERIFIED | Public HF Model `beyondnothing01/policyguard-4b` (HTTP 200 signed out) & Dataset `beyondnothing01/policyguard-4b-dataset` (HTTP 200) match local SHA-256 hashes identically. | Remote HF Dataset `README.md` returns HTTP `404` (completed card staged locally at `model_cards/HF_DATASET_README.md`, pending upload authorization). |
| **Kaggle** | 🟡 PARTIALLY VERIFIED | Public Kaggle Model `beyondnothing/policyguard-4b` (`pyTorch/lora/1`, HTTP 200 signed out) downloaded and SHA-256 matched (`972e4b37...` / `87bd5ac5...`). | Kaggle Model usability score is `2.67` with minimal rendered overview HTML (`ea1e5cf5`/`Apache` absent in signed-out HTML); eval notebooks are private. |
| **Documentation** | 🟡 PARTIALLY VERIFIED | Local `README.md`, `AGENT_HANDOFF.md`, `docs/SUBMISSION_KIT.md`, `model_cards/`, and audit/benchmark deliverables fully reconciled and independently checked after fixing Agent 11's example/count findings. | Public GitHub `origin/main` (`4aedf97e`) still serves stale `0.3.1` `README.md` and `[PENDING]` `docs/SUBMISSION_KIT.md` until user authorizes a push. |
| **Final submission** | ✅ VERIFIED PASS *(Locked)* | HackCulture ID `6b24ccae8773716018be8bec` verified `Submitted` / `under_review` (`18 Dec 11:33:52 AM IST`, ~36h ahead of extended deadline). | Portal form is permanently locked (`allow_multiple_submissions: false`); post-submission improvements apply to linked repos only with user authorization. |

---

## 2. Executive Metrics & Counts

- **Scope Reviewed:** `31` Python source/script/test files + `14` docs/cards/configs/notebook/demo + `8` dataset/manifest files in `data/` + `6` adapter files + `34` `outputs/eval/` artifacts + `4` `.tgz`/ZIP archives (`130` clean workspace files; `116` entries in `PolicyGuard-Final-Verified.zip`).
- **Total Confirmed Issues Identified:** `21` (**0** Critical, **6** High, **10** Medium, **5** Low) — full details in [BUG_FIX_REPORT.md](BUG_FIX_REPORT.md).
- **Fixed Locally:** `16` (`5` pre-existing 12:35 hotfixes + `11` post-submission hardening/packaging/doc fixes, plus all Agent 11 review findings resolved).
- **Remaining:** `5` (trained model schema/OOD edge cases, missing remote HF Dataset `README.md` / GitHub sync pending authorization, no local CUDA GPU, absent `mypy`).
- **Tests:** `77 passed, 0 failed, 0 skipped` (`pytest -v`), `ruff check` clean, `ruff format --check` `31/31` clean in ZIP, `compileall` clean, `SHA256SUMS` `114/114` verified.

---

## 3. Architectural & Platform Verification Highlights

1. **Adaption Dashboard & Experiment Identity Reconciled:** Live portal inspection resolved prior confusion between `ea1e5cf5` and `cd2eee5c`: `ea1e5cf5-29c7-493c-bdfc-da5e61208d6f` is the **AutoScientist Experiment ID** (`46m 31.7s`, 74 wins / 50 losses / 72 ties = 196 evals, Governance 40%→70%), and `cd2eee5c-430a-4246-8706-9c26bd35c5bc` is its **child SFT finetune job ID**. Both `.tgz` downloads are byte-identical Zstandard archives (`269f9900...`). Free-tier balance remains `1,250` available credits (`0` spent).
2. **Qwen3.5 Hybrid LoRA Verification:** Inspected `adapter_model.safetensors` directly (`256` `F32` tensors covering attention `q/k/v/o_proj` + MLP `gate/up/down_proj`, compatible with Qwen3.5's hybrid 24 `linear_attention` + 8 `full_attention` layer stack; `loader.py` maps `language_model.` prefix cleanly).
3. **Why Tuned Lost Points vs Its Own Ceiling:** Cross-checking predictions revealed that **95/104 (91.3%)** of `tuned`'s failures are structural (`70` flattened `ESCALATE_APPROVAL` `tool_call` missing nested `"arguments"` — `69/70` semantically exact otherwise — plus `24` invalid `CHECKS:` bullet counts [`22` 2-bullet + `2` 1-bullet] and `1` repetition loop). Addressing that format mismatch alone targets the gap between `74.00%` and ~`91%` Pass-All.

---

## 4. Independent Hackathon Judge Simulation (Agent 12 Summary)

> **Methodological Disclosure:** Official HackCulture Challenge rules publish **5 qualitative judging criteria** without numeric weights. Scores below (`/20` per criterion = `/100`, equal weight) are an **independent simulation estimate**, not official HackCulture weights, official scores, or winning probabilities.

| Official Criterion | Independent Est. | Summary Rationale |
|---|---:|---|
| 1. Measurable performance improvement over baseline | **16 / 20** | `+71.00 pp` vs 0-shot, `+16.25 pp` vs 3-shot (`74.00%`), significant OOD (`p=0.0248`) & adversarial (`p=2.06e-6`) lifts, `9/10` vs `1/10` `injected_allow`, Macro F1 `83.15%`, EN/HI gap `+0.40 pp`; deducted for `70` flattened escalations causing JSON Schema (`82.25%` vs `90.75%`) & `ESCALATE_APPROVAL` recall (`39.06%`) regressions, `test_ood_0034` false allow, and n.s. `test_id` (`p=0.2284`). |
| 2. Quality & originality of adapted training dataset | **14 / 20** | Clean bilingual 9-domain design, deterministic oracle, `0` held-out leakage, counterfactual minimal pairs; deducted for uploading `--raw` (`evaluation_status: null` in Adaptive Data) and narrow synthetic phrasing templates (`4.61e-5` loss). |
| 3. Real-world applicability & impact | **15 / 20** | Urgent agent guardrail use case, Hinglish coverage, sound advisory boundary (`gateway_api.py` + `demo/index.html`); deducted for low escalation recall and fixed 4-rule manifest format. |
| 4. Technical implementation & use of Adaption tools | **15 / 20** | Genuine AutoScientist & Visualize runs, Qwen3.5 key remapper, bounded Zstd loader, `77/77` verified tests; deducted for skipping Adaptive Data transform, 4/6-domain Visualize slice, and train/eval template mismatch. |
| 5. Open release quality & reproducibility *(live public vs local `v0.4.0`)* | **11 / 20** *(~15/20 if synced)* | Live HTTP 200 HF/Kaggle/GitHub/LinkedIn + byte-identical SHA-256 weights (`972e4b37...`) + exact offline replay; heavily deducted live because `origin/main` still serves stale `0.3.1` README (`"no trained weights"`), `[PENDING]` submission kit, pre-Zstd extractor, missing `LICENSE`, and HF Dataset `README.md` returns `404`. |
| **Total Estimate** | **71 / 100** | *(Strong **Top 10 candidate** on technical rigor & utility-preserving defense; **marginal for Top 3** without fixing escalation formatting, Adaptive Data execution, & syncing live GitHub/HF/Kaggle pages.)* |

**Top 5 Remaining High-Impact Improvements (Priority Order):**
1. **Sync `v0.4.0` & Missing Dataset Card (Immediate, Authorized Push Only):** Push local `v0.4.0` fixes/docs + `LICENSE` to GitHub `main`, upload `model_cards/HF_DATASET_README.md` to HF Dataset, and enrich Kaggle overview (`2.67` usability) + publish eval notebooks. *(Do NOT attempt HackCulture resubmission.)*
2. **Fix `70` Flattened `ESCALATE_APPROVAL` Schemas & Trace Formatting:** Align training format with `apply_chat_template(..., enable_thinking=False)` and verify schema nesting (`69/70` already semantically exact).
3. **Run Active Adaptive Data (`--adapt --validate-adapted`) & Full 6-Domain Visualize Chart:** Close `evaluation_status: null` and expand Visualize from `4` to `6` domains (`3,100/3,100` rows).
4. **Diversify Phrasing Beyond Seeded Templates:** Add realistic unstructured enterprise inputs and variable policy layouts to curb template overfitting (`4.61e-5` loss) and enum hallucinations (`test_ood_0034`).
5. **Normalize Parser Regex-Brace Tolerance & Record CUDA Forward Logit Parity:** Evaluate `allow_regex_quantifier_braces=True` on clean baseline reruns and verify fresh local GPU base-vs-adapter logit deltas.
