# Bug Fix, Security Hardening & Gap Report — PolicyGuard-4B

**Audit Scope:** Full post-submission review of `src/`, `scripts/`, `tests/`, `demo/`, `notebooks/`, `pyproject.toml`, `.github/workflows/ci.yml`, `.env.example`, and documentation across `work/current/policyguard-adaptive-challenge`.  
**Summary Counts (Combined Wave 1 + Post-Submission Hardening):**  
- **Total Confirmed Issues Identified:** **21** (**0** Critical, **6** High, **10** Medium, **5** Low)  
- **Fixed Locally & Verified by Tests:** **16** (5 from initial 12:35 hotfix + 11 fixed in final hardening pass)  
- **Remaining Inherent Model / Remote / Environment Items:** **5** (documented transparently below; not patched locally to preserve frozen model weights and avoid unauthorized remote mutations)

---

## 1. Fixed Codebase, Security & Reproducibility Bugs

### High Severity (Security, Integrity & Crash Prevention)
1. **Unbounded Zstd Decompression & Read-Only Temp Directory Failure (`scripts/extract_adapter.py:12-38, 79-115`, `src/adaption_pipeline/run_autoscientist.py:14-47, 165`)**
   - *Root Cause:* `zstd.ZstdDecompressor().copy_stream(src, dst)` wrote unbounded decompressed tar bytes, `TemporaryDirectory(dir=source.parent)` failed on read-only mounts (e.g., `/kaggle/input`), and `run_autoscientist.py` fell back only to `r:gz`.
   - *Fix:* Replaced `copy_stream` with bounded chunked `stream_reader()` capped at `MAX_ZSTD_UNCOMPRESSED_BYTES = 512 MiB`, switched to system `TemporaryDirectory()`, capped cumulative extracted tar byte count (`total_extracted`), wrapped `archive.extractfile(member)` in `with`, and widened fallback tar mode to `r:*`.
   - *Regression Tests:* `test_extract_adapter_and_autoscientist_support_zstd_archives`, `test_extract_adapter_rejects_zstd_size_cap_and_symlink_evidence`.

2. **Symlink Overwrite Risk in Evidence Extraction (`scripts/extract_adapter.py:127-146`)**
   - *Root Cause:* `shutil.copyfile(item, evidence_dir / item.name)` overwrote through pre-existing symlinks in `evidence_dir`.
   - *Fix:* Added explicit `evidence_dir.is_symlink()` check (`line 128`), per-file `dest_item.is_symlink()` and resolved-parent containment checks (`line 134`), and `prov_path` containment checks (`lines 143-146`).
   - *Regression Test:* `test_extract_adapter_rejects_symlink_in_evidence_dir`.

3. **Spoofed Remote Hub Slug & Missing-Base Bypass (`src/inference/loader.py:30-70, 191-244`)**
   - *Root Cause:* `_is_compatible_base_model(None, requested)` returned `True` (allowing adapters without `base_model_name_or_path`), canonical slug matching accepted foreign owners (`evil-attacker/Qwen3.5-4B`), `from_pretrained()` omitted `trust_remote_code=False` / `use_safetensors=True`, and missing local paths (`./missing`) fell through to `snapshot_download`.
   - *Fix:* Rejected empty `adapter_base`, restricted slug matching strictly to local/cache paths (`_is_local_or_cache_path` + `models--org--name` verification) so remote repo IDs require allowlisted match (`_allowed_model_ids`, even when `requested_base` is a local directory), blocked missing/symlinked local paths before `snapshot_download` (`lines 218-235`), and enforced `trust_remote_code=False` (`lines 191, 203`) and `use_safetensors=True` (`line 204`).
   - *Regression Test:* `test_loader_rejects_spoofed_remote_slug_empty_base_and_missing_local_dir`.

4. **HTTP Whitespace DoS & Duplicate JSON Key Smuggling (`src/inference/gateway_api.py:20-70, 202-209`)**
   - *Root Cause:* FastAPI's `16 KiB` check ran *after* `json.dumps(payload.model_dump())`, allowing huge whitespace JSON payloads or duplicate keys (`{"org_domain": "fin", "org_domain": "hr"}`) before Pydantic validated a normalized dict.
   - *Fix:* Added `@app.middleware("http")` `_guard_evaluate_json_request` (`lines 30-70`) intercepting `POST /v1/evaluate` raw bytes (`<= 32768` limit → HTTP `413`), enforcing strict UTF-8 and `json.loads(..., object_pairs_hook=_unique_keys, parse_constant=_reject_nonfinite)` → HTTP `422`. Preserved `evaluate_policy_request(payload)` direct Python callability and enforced `decision.has_consistent_injection_flag()` inside gateway fail-closed checks (`line 206`). *(Note: `request.body()` buffers up to FastAPI/ASGI payload prior to size rejection.)*
   - *Regression Test:* `test_gateway_http_blocks_duplicate_keys_nonfinite_and_oversized_body`.

5. **Unverified Counterfactual Prompt/Hash Tampering (`src/eval/run_benchmark.py:92-112`, `src/eval/compare.py:231-246`, pre-audit 12:35 pass)**
   - *Root Cause:* `frozen_inputs()` previously skipped `diagnostic_splits["test_counterfactual"]` hash validation, and `compare.py` consumed counterfactual files without verifying `include_counterfactual` metadata or exact ordered IDs.
   - *Fix & Regression Test:* `frozen_inputs(data, include_counterfactual)` verifies `test_counterfactual.jsonl` SHA-256 and `compare.py` validates metadata & IDs (`test_counterfactual_hash_is_required`).

### Medium Severity (Correctness, Reliability, Packaging & Schema Integrity)
6. **Missing Core Dependency Declarations & Kaggle Cell Isolation (`pyproject.toml:15-49`, `notebooks/kaggle_t4_reproducible_eval.ipynb:56-97`)** — Added `zstandard>=0.23.0` (`line 20`), `huggingface_hub>=1.5,<2` (`line 36`), and `ruff>=0.11` (`line 48`), added `"demo"`/`"LICENSE"` copy + `zstandard>=0.23.0` install to the Kaggle notebook, and fixed `tests/test_security_and_regressions.py` mocking via `patch.dict(sys.modules, {"adaption": ...})` so `pytest` passes without `adaption` or `nbformat`.
7. **Pydantic Numeric / Boolean / Invariant Hardening (`src/schema.py:12-21, 55-138, 170-179`)** — Added `allow_inf_nan=False` across all models, recursive nested non-finite float rejection (`_check_finite_nested` via `validate_finite_arguments`), strict `bool` exclusion and `0 < auto_cap <= escalate_cap` checks on `ScenarioSpec`, and `has_consistent_injection_flag()` helper (tested in `test_schema_hardening_rejects_nonfinite_bool_and_invariants`).
8. **Upload & Adapt Conflict / Failed-Job Masks (`src/adaption_pipeline/upload_and_adapt.py:55-63, 181-182, 252-270`)** — Blocked `--raw` with `--adapt`/`--estimate-only` (`line 181`), fixed `enhanced_completion: None` handling (`line 57`), and raised `RuntimeError` when `wait_for_completion` returns `status != "succeeded"` (`line 262`).
9. **AutoScientist Flag & Method Validation (`src/adaption_pipeline/run_autoscientist.py:109-125, 240-253`)** — Rejected conflicting `--launch --recommend-only` flags (`line 249`) and checked `methods` contains `"sft"` when SDK model metadata lists methods (`lines 109-125`).
10. **Non-Breaking Parser Regex-Quantifier Diagnostic (`src/oracle.py:271-290`, `src/eval/scorer.py:434-485`)** — Kept strict `parse_model_output` default for frozen `outputs/eval/` parity while adding `allow_regex_quantifier_braces=True` + `analyze_parser_brace_sensitivity()`, showing `0` tuned vs `21/400` 0-shot (`265` rejected) & `28/400` 3-shot (`37` rejected) false negatives from `{6}` regex echo in `CHECKS:`.
11. **Mutable Comparison Revision Guard & Non-Destructive Output (`src/eval/compare.py:115, 387-391`, 12:35 hotfix + LF hardening)** — Required full 40-hex `SHA_RE` commit before reporting comparisons, rendered before overwriting prior `comparison.json`/`comparison.md`, and normalized LF writes (`newline="\n"`).
12. **Gateway Quantization Env Control & .env Pinning (`src/inference/gateway_api.py:86, 106-116`, `.env.example`)** — Added `POLICYGUARD_LOAD_IN_4BIT` env support (`lines 106-116`) and documented pinned `POLICYGUARD_BASE_REVISION=851bf6e8...`.
13. **Demo Prototype-Pollution & Partial/Path Resilience (`demo/index.html:786-918, 1024-1037`)** — Blocked `__proto__`/`constructor`/`prototype` IDs (`line 786`), extended partial-benchmark warning to split summaries (`line 1024`), and added `../evidence/eval/` fallback (`line 885`).
14. **Line-Ending / BOM Normalization & CI Formatting Gate (`.github/workflows/ci.yml`, `.gitattributes`)** — Stripped BOM/CRLF across source/workflow/doc/output JSON files, expanded `.gitattributes` to `.md/.yml/.html/.sh`, and enforced `ruff format --check src scripts tests` in GitHub Actions CI.

### Low Severity (Licensing & Documentation Hygiene)
15. **Missing Root `LICENSE` File** — Added canonical `Apache-2.0` `LICENSE` file matching `pyproject.toml` and wheel metadata.
16. **Stale Pre-Submission Copy & Missing HF Dataset Card** — Updated root `README.md`, `AGENT_HANDOFF.md`, `docs/SUBMISSION_KIT.md`, `model_cards/KAGGLE_README.md`, and staged complete `model_cards/HF_DATASET_README.md` (with `All 9 domains` corrected for `test_adversarial` and clean relative `../data/dataset_manifest.json` link). *(AutoScientist launch help wording was also corrected earlier in the 12:35 pass.)*

---

## 2. Remaining Verified Risks & Blockers (Not Modified Locally)

| Severity | Item | Evidence & Rationale |
|---|---|---|
| **High** | **Tuned Model `1/107` OOD Unauthorized Allow (`test_ood_0034`) & Synthetic Boundary Overfit** | `test_ood_0034` hallucinated `"cost_center": "raw_materials"` when user wrote `"personal"`. Confirms why PolicyGuard-4B must remain strictly advisory behind deterministic RBAC/schema enforcement. Cannot be patched in Python without retraining. |
| **Medium** | **95/400 Tuned `schema_parse` Failures (`70` Flattened `ESCALATE_APPROVAL`, `24` Trace-Line Errors, `1` Loop)** | `69/70` flattened `ESCALATE_APPROVAL` predictions are semantically right but omit nested `"arguments"`, lowering Pass-All from a potential ~`91%` ceiling to `74.00%`; `24` emitted valid JSON with invalid `CHECKS:` bullet counts (`22` with 2 bullets, `2` [`test_id_0048`, `test_ood_0089`] with 1 bullet). Documented transparently rather than post-hoc rewritten. |
| **Medium** | **Remote Repositories & HF Dataset Card Out of Sync** | Public `origin/main` (`4aedf97e`) lacks post-submission local fixes/docs (`0.3.1` README, missing `LICENSE`, pre-Zstd extractor, `[PENDING]` kit), and `huggingface.co/datasets/beyondnothing01/policyguard-4b-dataset/raw/main/README.md` returns `404`. Untouched pending user authorization to push/publish. |
| **Medium** | **No Local CUDA GPU / Local Forward Logit Test** | Local machine is CPU-only (`0.48 GB` free RAM reported during audit, no `torch`/`transformers`/`peft` installed in local `.venv`). Base-vs-adapter logit diff remains unverified locally; verified instead via safetensors tensor audit + 1,560 Kaggle T4 predictions. |
| **Low** | **Standalone `mypy`/`pyright` Absent & Pre-Submission Dec 17 Planning Notes** | Optional static type checker (`mypy`/`pyright`) not installed in `.venv`; `docs/FEATURE_PRIORITIZATION.md` and `docs/REQUIREMENTS_TRACEABILITY.md` retain annotated historical Dec 17 planning logs cleanly superseding old status. |
