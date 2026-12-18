# Hackathon Compliance & Traceability Audit — PolicyGuard-4B

**Event:** [Adaptive Intelligence Challenge (Adaption × HackCulture)](https://hackculture.io/hackathons/adaptive-intelligence-challenge)  
**Official Docs:** [Adaption Documentation](https://docs.adaptionlabs.ai/) · [Organizer Challenge Guide](https://hackculture.io/blog/build-your-own-ai-model-adaptive-intelligence-challenge)  
**Audit Date:** 18 December 2026 (Post-Submission Verification)

> **Historical Submission vs Post-Submission Separation:**  
> The user submitted and locked the official HackCulture entry (**Submission ID `6b24ccae8773716018be8bec`**, status `Submitted` / `under_review`) on **18 December 2026 at 11:33:52 AM IST** (`2026-12-18T06:03:52.020Z`). Because `allow_multiple_submissions: false`, the portal form is **locked** (`"No further edits are possible at this stage"`). All security hardening, test additions, and report upgrades created after `11:33:52 AM IST` are documented explicitly as post-submission local improvements and never represented as part of the original locked submission.

---

## 1. Timeline, Deadline & Extension Verification

| Milestone | Verified Timestamp (IST / UTC) | Source Evidence | Compliance |
|---|---|---|---|
| **Original Final Submission Cutoff** | 17 Dec 2026, 11:59 PM IST (`18:29:00Z`) | Challenge portal countdown & Dec 14/16 emails | Superseded by official extension |
| **Extended Submission Deadline** | **19 Dec 2026, 11:59 PM IST** (`18:29:00Z`) | Organizer extension email (`1a2851395320313c`, Dec 17 17:36 UTC) & live HackCulture portal | Active window during lock |
| **Actual Submission Timestamp** | **18 Dec 2026, 11:33:52 AM IST** (`06:03:52.020Z`) | HackCulture receipt email (`1a287c025a0a12fb`) & live portal (`6b24ccae8773716018be8bec`) | ✅ **Submitted 36h 25m before extended cutoff** |
| **Evaluations & Judging Window** | 18 Dec 10:00 AM – 20 Dec 11:59 PM | Challenge portal schedule | Currently active |
| **Top 10 / Winner Announcements** | Top 10: 21 Dec 10:00–12:00 · Winners: 21 Dec 14:00–22:00 | Challenge portal schedule | Upcoming |

---

## 2. 22-Point Hackathon Compliance Checklist

| # | Checkpoint | Req Type | Status | Direct Evidence |
|---:|---|---|---|---|
| 1 | Registration completed | Mandatory | ✅ VERIFIED PASS | Organizer registration email (`1a255276aa44945b`), live HackCulture session (`beyondnothing01@gmail.com`) |
| 2 | Eligibility satisfied | Mandatory | ✅ VERIFIED PASS | Student verification confirmation (`1a2467ee48e1260a`), portal `"You're eligible"` badge |
| 3 | Individual participation satisfied | Mandatory | ✅ VERIFIED PASS | Single contributor (`Vikas Sharma` / `beyondnothing01@gmail.com`) across HackCulture, Adaption, HF, Kaggle, GitHub |
| 4 | Original work requirements satisfied | Mandatory | ✅ VERIFIED PASS | Custom seeded generators (`src/data_gen/`), oracle, schema, scorer, gateway, & domain templates authored for PolicyGuard-4B; synthetic templates disclosed as limitation |
| 5 | Adaption account correctly activated | Mandatory | ✅ VERIFIED PASS | Live Adaption org `d8d99fb7-4f52-4e61-a122-a85f59929d80` (`Free` plan, `1,250` available credits, `0` spent, `$0.00` billed) |
| 6 | Adaptive Data genuinely used | Mandatory (Tool) | 🟡 PARTIALLY VERIFIED | Dataset `a567246d-9deb-47bb-a992-d9ace9b0d1d8` uploaded (`3,100` rows) via SDK in `--raw` (`ingestion_mode: "passthrough"`); `"This dataset hasn't been adapted yet"` (`evaluation_status: null`) — Blueprint synthesis was intentionally bypassed to protect strict `CHECKS:` + JSON oracle labels |
| 7 | AutoScientist genuinely used | Mandatory (Tool) | ✅ VERIFIED PASS | Live Adaption API & `autoscientist_summary.json`: Experiment `ea1e5cf5-29c7-493c-bdfc-da5e61208d6f` (2 iterations, `46m 31.7s`, `best_win_rate: 0.5612`, 196 evals) / child finetune job `cd2eee5c-430a-4246-8706-9c26bd35c5bc`; confirmation email `1a28473f6c257abd` |
| 8 | Visualize genuinely used | Mandatory (Tool) | ✅ VERIFIED PASS | Live Visualize chart session `639addd3-9f28-4f4a-8193-7447349ead14` (pinned chart `f3b53fec-8d79-4690-91b7-5eb3219707c2`); pixel bar check confirms coverage of 4 of 6 training domains (`2,067 / 3,100` rows; maps `saas_iam_access` → `cloud_iam_ops`, omits `healthcare_clinic_ops` & `cloud_devops_deploy`) |
| 9 | Original training dataset prepared | Mandatory | ✅ VERIFIED PASS | `data/train_core.jsonl` (3,100 rows) + `data/train_adaption_upload.jsonl` (3,100 rows); deterministic regen SHA-256 identical; 0 held-out leakage |
| 10 | Base model benchmark completed | Mandatory | ✅ VERIFIED PASS | Kaggle T4 runs on pinned `Qwen/Qwen3.5-4B@851bf6e8...`: zero-shot (`4835.9s`, `12/400` = `3.00%`) and three-shot (`6107.7s`, `231/400` = `57.75%`) |
| 11 | Fine-tuning completed | Mandatory | ✅ VERIFIED PASS | AutoScientist `ea1e5cf5` succeeded (`r=32`, `alpha=64`, 4 epochs, 88 steps, loss `0.8218 -> 4.61e-5`, eval loss `4.415e-3 -> 7.936e-5`, `0` NaN batches) |
| 12 | Performance improvement demonstrated | Mandatory | ✅ VERIFIED PASS | Tuned T4 eval (`5363.6s`): `296/400` (`74.00%`) vs `3.00%` 0-shot (`+71.00 pp`) and `57.75%` 3-shot (`+16.25 pp`, `p=2.06e-6` on adversarial, `p=0.0248` on OOD, `p=0.2284` n.s. on ID) |
| 13 | Training run and checkpoint verified | Mandatory | ✅ VERIFIED PASS | Extracted `adapter_model.safetensors` (`169,907,160` B, `256` `F32` tensors, 0 NaNs/zeros) + `adapter_config.json` (`10,269` B) SHA-256 matched across Zstd `.tgz` & extracted dir |
| 14 | Open weights exported | Mandatory | ✅ VERIFIED PASS | Exported `.tgz` (`269f9900...`) extracted cleanly via Zstd reader (`checkpoints/best_adapter/`) |
| 15 | Hugging Face model published | Mandatory | ✅ VERIFIED PASS | Public HTTP 200 signed out at `huggingface.co/beyondnothing01/policyguard-4b`; weights/config SHA-256 identical to local |
| 16 | Kaggle model published | Mandatory | ✅ VERIFIED PASS | Public HTTP 200 signed out at `kaggle.com/models/beyondnothing/policyguard-4b` (`pyTorch/lora/1`); downloaded archive weights/config SHA-256 identical to local & HF |
| 17 | Model cards completed | Recommended / Quality | 🟡 PARTIALLY VERIFIED | HF Model card populated (`beyondnothing01/policyguard-4b`); HF Dataset card `README.md` missing remotely (HTTP 404 — staged locally in `model_cards/HF_DATASET_README.md`); Kaggle page minimal (`usability: 2.67`) |
| 18 | Reproduction documentation completed | Mandatory / Quality | 🟡 PARTIALLY VERIFIED | Local repo README/handoff/audit docs upgraded post-submission; live GitHub `origin/main` (`4aedf97e`) still has pre-fix Zstd omission, `[PENDING]` in `docs/SUBMISSION_KIT.md`, and stale `0.3.1` copy in root `README.md` |
| 19 | Repository accessible where applicable | Recommended / Submitted | ✅ VERIFIED PASS | Public HTTP 200 at `https://github.com/vikassharma270907-alt/policyguard-4b` (CI workflow green) |
| 20 | Required submission fields completed | Mandatory | ✅ VERIFIED PASS | HackCulture form verified: Theme, Title, Idea Description, LinkedIn URL (`share-7539569937653198848-ze29`), Kaggle URL, Hugging Face URL, GitHub URL |
| 21 | Final submission confirmation verified | Mandatory | ✅ VERIFIED PASS | Email confirmation `1a287c025a0a12fb` + live HackCulture submission receipt `6b24ccae8773716018be8bec` (`Submitted` / `under_review`) |
| 22 | Deadline compliance verified | Mandatory | ✅ VERIFIED PASS | Submitted `18 Dec 2026 11:33:52 AM IST` cleanly ahead of `19 Dec 2026 11:59 PM IST` extended cutoff |

---

## 3. Compliance Traceability Matrix

| Requirement | Official Source | Project Evidence | Status | Missing Work | Required Action |
|---|---|---|---|---|---|
| **Build & Fine-Tune on Adaption Platform (`Qwen/Qwen3.5-4B`)** | HackCulture Challenge Page & Adaption Quickstart | Experiment `ea1e5cf5-29c7-493c-bdfc-da5e61208d6f` / Job `cd2eee5c-430a-4246-8706-9c26bd35c5bc`; email `1a28473f6c257abd` | ✅ VERIFIED PASS | Base alias `togethercomputer/Qwen3.5-4B` training commit not exposed in public metadata | Document parent/child IDs and base alias mapping cleanly (done locally) |
| **Use Adaptive Data (`a567246d...`)** | HackCulture Judging Criteria ("Use of Adaption tools") | Uploaded `train_adaption_upload.jsonl` (`3,100` rows, `ingestion_mode: "passthrough"`) | 🟡 PARTIALLY VERIFIED | Blueprint transformation not executed (`evaluation_status: null`) | Clearly explain `--raw` schema-preservation decision & quote/validation tooling in docs (done locally); optional synthetic rewrite stays deferred |
| **Use Visualize** | Challenge Rules / Submission Expectations | Chart `639addd3-9f28-4f4a-8193-7447349ead14` & `assets/visualize_decisions_by_domain_language.png` | ✅ VERIFIED PASS | Chart covers 4 of 6 domains (`2,067` of `3,100` rows) & relabels `saas_iam_access` | Document partial chart slice accurately without claiming all 6 domains were rendered in that PNG |
| **Measure Improvement Over Baseline** | Organizer Guide & Evaluation Criteria | Kaggle T4 runs on 400 held-out + 120 counterfactual pairs (`3.00% -> 57.75% -> 74.00%`) | ✅ VERIFIED PASS | Fresh local GPU logit forward pass unrun locally (no CUDA GPU) | Keep frozen T4 evidence intact; disclose `schema_parse` (95/400) & regex brace sensitivity honestly |
| **Open-Weight Release (HF + Kaggle + Apache-2.0)** | Challenge Open-Release Rules | Public HTTP 200 on HF Model, HF Dataset, Kaggle Model; SHA-256 weight/config equality confirmed | 🟡 PARTIALLY VERIFIED | Remote HF Dataset `README.md` returns 404; remote Kaggle metadata incomplete; root `LICENSE` missing from `origin/main` | With user authorization, upload staged `model_cards/HF_DATASET_README.md` to HF Dataset & push local fixes to GitHub `main` |
| **Social Proof (LinkedIn Post)** | HackCulture Submission Form Field | Public LinkedIn post `share-7539569937653198848-ze29` (HTTP 200 signed out) | ✅ VERIFIED PASS | None (`--` post is live) | Preserve URL |
| **One-Shot Form Submission Before Extended Cutoff** | Extension Email `1a2851395320313c` & Receipt `1a287c025a0a12fb` | Submission `6b24ccae8773716018be8bec` locked at `18 Dec 11:33:52 AM IST` | ✅ VERIFIED PASS | Form locked (`allow_multiple_submissions: false`) | Do NOT attempt resubmission; frame all improvements cleanly as post-submission hardening |
