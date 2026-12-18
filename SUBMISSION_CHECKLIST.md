# Submission & Post-Submission Readiness Checklist — PolicyGuard-4B

**Verified Date:** 18 December 2026  
**HackCulture Portal:** Locked (`Submission ID 6b24ccae8773716018be8bec`, submitted `11:33:52 AM IST`, extended cutoff `19 Dec 2026 11:59 PM IST`)

## Pre-Deadline Locked Submission Items (Verified Complete)
- [x] HackCulture registration & student eligibility verified (`beyondnothing01@gmail.com`)
- [x] Extended deadline & one-shot submission confirmation verified (`Dec 18 11:33:52 AM IST < Dec 19 11:59 PM IST`)
- [x] Adaption account verified (`d8d99fb7-4f52-4e61-a122-a85f59929d80`, Free plan, `1,250` available credits, `$0.00` billed)
- [x] Dataset uploaded to Adaption (`a567246d-9deb-47bb-a992-d9ace9b0d1d8`, `3,100` rows, `ingestion_mode="passthrough"`)
- [x] Visualize chart created (`639addd3-9f28-4f4a-8193-7447349ead14`, `2,067` rows across 4 of 6 domains)
- [x] AutoScientist SFT LoRA job succeeded (Experiment `ea1e5cf5-29c7-493c-bdfc-da5e61208d6f` / Job `cd2eee5c-430a-4246-8706-9c26bd35c5bc`, `r=32`, `alpha=64`, 4 epochs, `best_win_rate=0.5612`)
- [x] Kaggle T4 baselines & tuned evaluation completed on pinned `Qwen/Qwen3.5-4B@851bf6e8...` (`3.00% -> 57.75% -> 74.00%` Pass-All)
- [x] Hugging Face public model (`beyondnothing01/policyguard-4b`) & public dataset (`beyondnothing01/policyguard-4b-dataset`) live HTTP 200
- [x] Kaggle public model (`beyondnothing/policyguard-4b`, `pyTorch/lora/1`) live HTTP 200 with byte-identical SHA-256 weights & config
- [x] Public GitHub repository (`vikassharma270907-alt/policyguard-4b`) live HTTP 200
- [x] Required LinkedIn post published (`share-7539569937653198848-ze29`, HTTP 200)

## Post-Submission Local Verification Items (Completed Locally — Separate from Original Locked Submission)
- [x] Zstd decompression cap & read-only temp dir fix (`extract_adapter.py`, `run_autoscientist.py`)
- [x] HTTP body size cap + duplicate JSON key rejection (`gateway_api.py`), base model slug allowlist (`loader.py`), Pydantic schema hardening (`schema.py`)
- [x] Missing dependencies (`zstandard`, `huggingface_hub`, `ruff`) & `Apache-2.0` `LICENSE` added; LF normalization & CI format check added
- [x] Offline test suite (`77/77` passed), Ruff lint/format, `compileall`, dataset SHA-256 regen, `compare.py` replay, wheel build verified
- [x] Missing HF Dataset card authored locally (`model_cards/HF_DATASET_README.md`) and documentation reconciled (`README.md`, `AGENT_HANDOFF.md`, `SUBMISSION_KIT.md`)

## Remaining Authorized Actions (If User Elects to Sync Remote Assets Only — Do NOT Attempt HackCulture Resubmission)
- [ ] Upload `model_cards/HF_DATASET_README.md` as `README.md` to `https://huggingface.co/datasets/beyondnothing01/policyguard-4b-dataset` (fixes remote HTTP 404 dataset card)
- [ ] Push local verified commits (`src/`, `scripts/`, `tests/`, `pyproject.toml`, `LICENSE`, `README.md`, docs, audit reports) to `https://github.com/vikassharma270907-alt/policyguard-4b` `main` (replaces pre-fix Zstd scripts, `[PENDING]` kit placeholders, and stale `0.3.1` README)
- [ ] Optionally populate the Kaggle Model overview & usability metadata on `https://www.kaggle.com/models/beyondnothing/policyguard-4b` (currently usability `2.67`)
- [ ] *(Post-hackathon model improvement)* Re-train with aligned chat-template `messages` formatting & format reinforcement to fix the `70` flattened `ESCALATE_APPROVAL` schemas, `24` short `CHECKS:` traces (`22` two-bullet + `2` one-bullet), and `test_ood_0034` OOD false allow; always retain deterministic RBAC/schema enforcement outside the LLM
