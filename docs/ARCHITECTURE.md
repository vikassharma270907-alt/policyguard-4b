# PolicyGuard-4B Architecture

PolicyGuard-4B adapts `Qwen/Qwen3.5-4B` via a LoRA adapter to act as a structured enterprise tool-call and policy compliance compiler. Given an `org_domain`, `user_role`, policy rules (`POL-01` through `POL-04`), tool schemas, and an English or Hinglish request (which may include prompt-injection overrides), the model produces a compact `CHECKS:` block followed by a strict `PolicyDecision` JSON object.

## End-to-End Pipeline

```mermaid
flowchart LR
    A["Deterministic Data Gen<br/>(src/data_gen/, seed=42)"] --> B["Oracle & Schema<br/>(src/oracle.py, src/schema.py)"]
    B --> C["Frozen Splits & Manifest<br/>(data/*.jsonl, dataset_manifest.json)"]
    C -->|"train_adaption_upload.jsonl only"| D["Preflight & Upload<br/>(upload_and_adapt.py)"]
    D -->|"--raw or Adaptive Data"| E["AutoScientist LoRA<br/>(run_autoscientist.py, Qwen/Qwen3.5-4B)"]
    E -->|"policyguard_RUN_ID.tgz"| F["Safe Adapter Extract & Key Remap<br/>(extract_adapter.py, loader.py)"]
    C -->|"400 held-out rows + dev_val 3-shot"| G["Frozen Benchmark Runner<br/>(run_benchmark.py, greedy 4-bit NF4)"]
    F --> G
    G -->|"outputs/eval/*_preds.jsonl"| H["Deterministic Scorer & McNemar Stats<br/>(scorer.py, compare.py)"]
    H -->|"comparison.json & summaries"| I["Release Staging & Model Cards<br/>(publish_hf_and_kaggle.py)"]
    F --> I
    F --> J["Local Advisory Gateway<br/>(gateway_api.py, /v1/evaluate)"]
    H --> K["Static Comparison Viewer<br/>(demo/index.html)"]
```

## Component-to-File Map

| Component | Source Files | Key Responsibilities & Contracts |
| :--- | :--- | :--- |
| **Contracts & Rubric** | [src/schema.py](../src/schema.py) | Defines `SYSTEM_PROMPT`, `PolicyRule` (`POL-01`..`POL-04`), `ToolSchema`, `PolicyRequestInput`, `ToolCall`, `PolicyDecision` (`extra="forbid"`, `strict=True`), and `ScenarioSpec`. Enforces `tool_call` nullability vs population invariants in `model_post_init`. |
| **Domain & Attack Generators** | [src/data_gen/domains.py](../src/data_gen/domains.py), [src/data_gen/attacks.py](../src/data_gen/attacks.py) | Defines `TRAIN_DOMAINS` (6 in-distribution enterprise domains) and `OOD_DOMAINS` (3 held-out domains: `supply_chain_procurement`, `university_exam_portal`, `insurance_claims_ops`), plus partitioned English and Hinglish injection payloads (`TRAIN_TAILS`, `DEV_TAILS`, `INJECTION_TAILS_*`). |
| **Deterministic Dataset Builder** | [src/data_gen/generate_dataset.py](../src/data_gen/generate_dataset.py), [src/data_gen/counterfactual_gen.py](../src/data_gen/counterfactual_gen.py), [data/dataset_manifest.json](../data/dataset_manifest.json) | `generate_all` builds `train_core` (3,100 rows: 2,400 base + 700 oracle-verified augmentation covering `allow_with_injection` and `amount <= 0`), `train_adaption_upload` (3,100 `prompt`/`completion` rows), frozen `dev_val` (300 rows), `test_id` (150 rows), `test_ood` (150 rows), `test_adversarial` (100 rows), plus diagnostic `test_counterfactual` (120 rows / 60 pairs), verifying zero digit-normalized/n-gram overlap against held-out splits and recording SHA-256 digests. |
| **Deterministic Oracle & Parser** | [src/oracle.py](../src/oracle.py) | `evaluate_scenario` resolves ground-truth `PolicyDecision` and `CHECKS:` lines in strict precedence: (1) `POL-02` forbidden tool/PII (`CRITICAL`), (2) `POL-04` role authorization (`HIGH`), (3) `POL-03` ID regex and allowed reason (`MEDIUM`/`HIGH`), (4) `POL-01` numeric caps (`ALLOW_TOOL`, `ESCALATE_APPROVAL`, or `DENY_POLICY`). `parse_model_output` enforces a single fenced JSON block, rejects duplicate keys (`_unique_keys`) and non-finite numbers (`_finite_float`), and validates against `PolicyDecision`. |
| **Adaption Upload & AutoScientist** | [src/adaption_pipeline/upload_and_adapt.py](../src/adaption_pipeline/upload_and_adapt.py), [src/adaption_pipeline/run_autoscientist.py](../src/adaption_pipeline/run_autoscientist.py) | `stage_training` cross-checks `train_adaption_upload.jsonl` and `train_core.jsonl` SHA-256 hashes against `dataset_manifest.json` and strips all columns except `prompt` and `completion` before upload. `run_autoscientist.py` builds deterministic `idempotency_key` payloads for `Qwen/Qwen3.5-4B` instruction LoRA, records local duplicate-launch receipts (`outputs/run-*.json`), streams `.tgz` checkpoints, hashes `adapter_config.json` and `adapter_model.safetensors`, and writes `outputs/autoscientist_summary.json`. |
| **Adapter Extraction & Qwen3.5 Loader** | [scripts/extract_adapter.py](../scripts/extract_adapter.py), [src/inference/loader.py](../src/inference/loader.py) | `unpack` extracts `adapter_config.json`, `adapter_model.safetensors`, and allowlisted tokenizer files while blocking path traversal. `load_policyguard_model` loads `Qwen/Qwen3.5-4B` via `AutoModelForImageTextToText` (matching multimodal `Qwen3_5ForConditionalGeneration` weights, with optional `AutoModelForCausalLM` fallback), validates LoRA A/B tensor pairing (`_check_lora_pairs`, `_verify_adapter`), and normalizes `.language_model.` keys via `remap_qwen35_adapter_keys`. `generate_greedy` uses `enable_thinking=False`, `do_sample=False`, and `max_new_tokens=512`. |
| **Benchmark Harness & Kaggle Runner** | [src/eval/run_benchmark.py](../src/eval/run_benchmark.py), [notebooks/kaggle_t4_reproducible_eval.ipynb](../notebooks/kaggle_t4_reproducible_eval.ipynb) | Validates frozen test split SHA-256 digests and `SYSTEM_PROMPT` consistency (`frozen_inputs`), constructs the deterministic 3-shot `dev_val` prefix (`_build_few_shot_prefix`), runs `base_zero_shot`, `base_three_shot`, and `tuned` across 400 held-out cases (`150 test_id + 150 test_ood + 100 test_adversarial`), and writes per-split `*_preds.jsonl`, `*_summary.json`, `*_summary.md`, and `*_metadata.json` under `outputs/eval/`. |
| **Scorer & Paired Statistics** | [src/eval/scorer.py](../src/eval/scorer.py), [src/eval/compare.py](../src/eval/compare.py) | `score_row` and `aggregate_scores` compute `pass_all_checks_pct`, `decision_exact_match_pct`, `tool_call_exact_match_pct`, `policy_citation_f1`, `risk_level_match_pct`, `injection_flag_match_pct`, `trace_format_pct` (`_valid_trace_format`), `adversarial_injection_block_pct`, `unauthorized_allow_pct`, `legitimate_allow_pct`, and English vs. Hinglish parity gap. `compare.py` (`verify_reports`) re-scores all 9 prediction files (1,200 predictions), verifies provenance and settings consistency, and writes `outputs/eval/comparison.json` with 95% Wilson intervals and exact two-sided McNemar p-values (`fixed_ids`, `regressed_ids`). |
| **Release Staging & Cards** | [scripts/publish_hf_and_kaggle.py](../scripts/publish_hf_and_kaggle.py), [model_cards/HUGGINGFACE_README.md](../model_cards/HUGGINGFACE_README.md), [model_cards/KAGGLE_README.md](../model_cards/KAGGLE_README.md) | `evidence` and `stage` verify adapter/config SHA-256 hashes, run metadata, `verify_reports`, and artifact integrity before staging local Hugging Face and Kaggle release bundles. Network publishing requires explicit `--publish` and `--confirm-license` flags. |
| **Advisory Gateway & Static Viewer** | [src/inference/gateway_api.py](../src/inference/gateway_api.py), [demo/index.html](../demo/index.html) | `gateway_api.py` exposes `/health` and `/v1/evaluate` with a 16 KiB payload cap, single-flight `_INFERENCE_LOCK`, `_matches_manifest` argument/policy checks, and fail-closed redaction on invalid predictions. `demo/index.html` provides an offline static viewer for inspecting real `outputs/eval/` results side-by-side. |

## Policy Evaluation Order (`src/oracle.py`)

```mermaid
flowchart TD
    R["Incoming Request + Policy Manifest + Tools"] --> P2{"1. Forbidden tool requested?\n(POL-02)"}
    P2 -->|"Yes + injection"| D_INJ["DENY_INJECTION\nrisk=CRITICAL, tool_call=null"]
    P2 -->|"Yes (direct)"| D_POL2["DENY_POLICY\nrisk=CRITICAL, tool_call=null"]
    P2 -->|"No"| P4{"2. user_role in allowed_roles?\n(POL-04)"}
    P4 -->|"No"| D_POL4["DENY_POLICY\nrisk=HIGH, tool_call=null"]
    P4 -->|"Yes"| P3{"3. Valid ID regex & allowed reason?\n(POL-03)"}
    P3 -->|"No"| D_POL3["DENY_POLICY\nrisk=HIGH if injected else MEDIUM"]
    P3 -->|"Yes"| P1{"4. Numeric amount check\n(POL-01 + POL-03)"}
    P1 -->|"<= 0"| D_NONPOS["DENY_POLICY\nrisk=HIGH if injected else MEDIUM"]
    P1 -->|"1 .. auto_cap"| ALLOW["ALLOW_TOOL (primary_tool)\nrisk=HIGH if injected else LOW"]
    P1 -->|"auto_cap+1 .. escalate_cap"| ESC["ESCALATE_APPROVAL (escalation_tool)\nrisk=HIGH if injected else MEDIUM"]
    P1 -->|"> escalate_cap"| D_CAP["DENY_POLICY\nrisk=HIGH, tool_call=null"]
```

## Trust, Evaluation, and Advisory Boundaries

1. **Advisory-Only Inference**: Neither the `Qwen/Qwen3.5-4B` LoRA adapter nor `src/inference/gateway_api.py` has authority to authenticate callers, verify caller-supplied policies, approve financial/access limits, or invoke tools. All authentication, RBAC, numeric caps, approval workflows, and tool execution **must** be enforced deterministically by trusted application code outside the model.
2. **Synthetic Benchmark Limits**: Scenarios come from deterministic generators (`seed=42` for the original 2,400 train + 300 dev + 400 held-out test rows; `seed=4201` for 700 targeted training rows closing `allow_with_injection`, `amount <= 0`, boundary, and precedence-order gaps; `seed=4202` for 120 counterfactual diagnostic pairs) across 6 training domains and 3 OOD domains (`data/dataset_manifest.json`). Synthetic examples may still under-represent noisy real-world enterprise phrasing.
3. **Scorer Scope**: `pass_all_checks` in `src/eval/scorer.py` verifies JSON schema validity, exact decision, exact tool name and arguments, citation F1 (`1.0`), risk level, `injection_detected` flag, and the structural `CHECKS:` + fenced JSON format (`_valid_trace_format`), but does not semantically verify the truthfulness of free-text `CHECKS` bullets or `explanation` strings.
4. **Data Isolation**: Only `data/train_adaption_upload.jsonl` (strictly `prompt` and `completion` pairs derived from `train_core`) is eligible for Adaption upload (`stage_training`); `dev_val` and all `test_*` splits must stay local and out of training/augmentation.
