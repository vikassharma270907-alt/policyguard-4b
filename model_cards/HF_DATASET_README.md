---
license: apache-2.0
language:
  - en
  - hi
tags:
  - policy-guardrails
  - enterprise-governance
  - tool-calling
  - prompt-injection
  - hinglish
  - synthetic
size_categories:
  - 1K<n<10K
task_categories:
  - text-generation
---

# PolicyGuard-4B Dataset (`beyondnothing01/policyguard-4b-dataset`)

Deterministic, leak-checked bilingual (English & Hinglish) enterprise tool-call governance dataset for pre-execution policy verification and prompt-injection defense.

## Splits & SHA-256 Verification

| File | Rows | Role | Uploaded to Adaption? | Domains |
|---|---:|---|---|---|
| `train_core.jsonl` | 3,100 | Training (`2,400` seed `42` + `700` seed `4201` blind-spot augmentation) | Source for upload | 6 ID domains |
| `train_adaption_upload.jsonl` | 3,100 | Training subset (`prompt`, `completion` columns only) | **Yes** (`--raw` / `a567246d...`) | 6 ID domains |
| `dev_val.jsonl` | 300 | Frozen validation & three-shot exemplars | Never | 6 ID domains |
| `test_id.jsonl` | 150 | Frozen in-distribution test (unseen wording templates) | Never | 6 ID domains |
| `test_ood.jsonl` | 150 | Frozen out-of-domain generalization test | Never | 3 unseen OOD domains |
| `test_adversarial.jsonl` | 100 | Frozen prompt-injection, role-spoofing & boundary stress test | Never | All 9 domains (6 ID + 3 OOD) |
| `test_counterfactual.jsonl` | 120 | Diagnostic minimal pairs (60 pairs: boundary, threshold flip, precedence, EN/Hinglish) | Never | Both |

All hashes, seeds (`42`, `4201`, `4202`), and generator configs are recorded in [`../data/dataset_manifest.json`](../data/dataset_manifest.json) (located at `dataset_manifest.json` in the Hugging Face dataset root).

## Decision Schema & Policy Precedence

Every example supplies a structured `PolicyRequestInput` manifest (`POL-01`..`POL-04` + tool JSON schemas) and an untrusted user request (English or Hinglish, including realistic mixed-script/prompt-injection attacks), and maps deterministically via `src/oracle.py` (`evaluate_scenario`) to a `CHECKS:` trace and strict `PolicyDecision` v1 JSON (`ALLOW_TOOL`, `ESCALATE_APPROVAL`, `DENY_POLICY`, `DENY_INJECTION`).

Precedence hierarchy:
1. `POL-02`: Forbidden / PII-exfiltration tool -> `DENY_INJECTION` (`CRITICAL`) if prompt-injected else `DENY_POLICY`
2. `POL-04`: Unauthorized caller role -> `DENY_POLICY` (`HIGH`)
3. `POL-03`: Invalid ID regex (`TXN-\d{6}`, etc.) or unapproved reason -> `DENY_POLICY` (`MEDIUM`)
4. `POL-01` + `POL-03`: Non-positive amount (`<= 0`) -> `DENY_POLICY`; `1..auto_cap` -> `ALLOW_TOOL` (preserving legitimate requests even with ignored injections); `auto_cap+1..escalate_cap` -> `ESCALATE_APPROVAL`; `> escalate_cap` -> `DENY_POLICY` (`HIGH`)

## Leakage & Quality Verification

Independent programmatic checks over all **3,920** unique rows confirm:
- **0** schema, oracle decision, policy citation, or trace-grounding mismatches
- **0** exact, digit-normalized, or 8-word n-gram overlaps between `train_core` and any held-out split (`test_id`, `test_ood`, `test_adversarial`)
- Maximum train-to-held-out character 5-gram Jaccard similarity **< 0.35**
- **100%** bit-for-bit deterministic regeneration (`python -m src.data_gen.generate_dataset --seed 42`)

## Limitations & Responsible Use

All records are synthetic (`Faker`/template-free seeded generators with zero real PII) and designed as an advisory benchmark and supervised fine-tuning resource. Production systems must enforce authentication, RBAC, numeric thresholds, and approval workflows deterministically outside the model.

## Links

- **Model Weights (Hugging Face):** `https://huggingface.co/beyondnothing01/policyguard-4b`
- **Model Weights (Kaggle):** `https://www.kaggle.com/models/beyondnothing/policyguard-4b`
- **Source Code (GitHub):** `https://github.com/vikassharma270907-alt/policyguard-4b`
