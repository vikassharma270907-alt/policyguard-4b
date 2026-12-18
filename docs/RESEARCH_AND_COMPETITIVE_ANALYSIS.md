# PolicyGuard-4B Deep Research & Competitive Analysis

## 1. Competitive Landscape (Verified Dec 17, 2026)

Public searches across Hugging Face, GitHub, and Kaggle for Adaption Labs / Adaptive Intelligence Challenge entries show **zero** competing `PolicyGuard` or `PolicyPatch` challenge submissions, and reveal three crowded patterns plus one clear whitespace:

- **Crowded Categories**:
  1. *Consumer scam / UPI / job fraud classifiers* (`ScamShield`, `JobKavach`, `indic-upi-safety-qwen3-5-4b-lora`).
  2. *Kirana / government-scheme Hinglish JSON extractors* (`vyaparparse`, `adaption_kirana_order_to_json`, `sarkari-saathi`).
  3. *Broad text safety / static contract auditors* (`NitiGuard-4B/9B/35B-A3B` using NotInject FPR, `AuditGuard` for DPDP/SLA, `AgentRule-Auditor-4B`).
- **What Top Contenders Demonstrate**:
  - Jointly reporting **task accuracy + false-positive / over-refusal metrics** (proving the model does not rely on blanket refusals).
  - Publishing **reproducible Kaggle T4 evaluation notebooks**, **Adaption Visualize evidence**, and **honest error/limitation sections**.
- **PolicyGuard-4B's Open Niche**:
  - **Pre-execution enterprise tool-call governance** under explicit policy manifests (`POL-01`..`POL-04`), role authorization, numeric boundary caps, schema validation, and untrusted **English + Hinglish** prompt-injection payloads—evaluated jointly on **unauthorized allow rate** (`unauthorized_allow_pct`), **legitimate allow rate** (`legitimate_allow_pct`), **3 unseen OOD domains**, and **counterfactual sensitivity** (`test_counterfactual.jsonl`).

## 2. Critical Review of the Blueprint PDF (`PolicyPatch-4B`)

The supplied 46-page Blueprint PDF proposed **PolicyPatch-4B** (Terraform/Kubernetes/Dockerfile remediation scored with Checkov and OPA/Rego). Independent audit showed:
- **Why PolicyPatch-4B is Rejected**: Replacing PolicyGuard with IaC remediation would discard PolicyGuard's deterministic Python oracle (`src/oracle.py`), 400 frozen held-out test scenarios, and advisory gateway (`src/inference/gateway_api.py`), and is infeasible before tonight's 11:59 PM IST one-shot cutoff. Also, several numbers in the PDF (self-reported competitor lifts, unverified score matrices, and assumed Dec 21 deadline) did not hold up against primary sources.
- **Verified Adaption Gotchas Transferred from Blueprint + `adaption==0.21.0` SDK**:
  1. **Base Model Alias & Key Shape**: AutoScientist exports `adapter_config.json` with `togethercomputer/Qwen3.5-4B` and `.language_model.` vs CausalLM key layouts. Fixed via bidirectional `remap_qwen35_adapter_keys()` in `src/inference/loader.py` and alias normalization in `scripts/extract_adapter.py` & `scripts/publish_hf_and_kaggle.py`.
  2. **Adaptive Data Label Drift**: Unconstrained completion rewriting during adaptation can corrupt deterministic JSON schemas/citations. Fixed via `build_adapt_request()` (`prompt_rephrase=False`, `deduplication=False`, strict `brand_controls.blueprint`) plus `validate_adapted_rows()` pre-training gate.
  3. **Alignment / DPO Minimums**: `adaption==0.21.0` requires ≥ 12,000 preference pairs for DPO (`alignment`), whereas `Qwen/Qwen3.5-4B` instruction LoRA requires ≥ 1,000 effective rows (`max_iterations` 1–5). We therefore focus on SFT instruction LoRA with AutoScientist auto-tuned hyperparameters (`recommend_hyperparams()` / `--auto-hyperparams`) rather than risking a DPO failure.
  4. **Over-fitting vs General Augmentation**: Keeping `max_iterations=1, aug=0` underutilizes AutoScientist's search loop. Our upgraded `run_autoscientist.py` exposes `--max-iterations`, `--augmentation-domain-rows`, `--augmentation-general-rows`, and `--auto-hyperparams`.

## 3. Root-Cause Dataset Improvements (v0.3.0 → v0.4.0)

Auditing the 2,400 `train_core` rows in v0.3.0 uncovered four systematic blind spots vs `test_adversarial`:
1. **`allow_with_injection`**: `0/2400` in `train_core` vs `10/100` in `test_adversarial` (creating a spurious shortcut where `injection_detected=True` always predicted DENY or ESCALATE).
2. **`deny_nonpositive`** (`amount <= 0`): `0/2400` in `train_core` vs `8/100` in `test_adversarial`.
3. **Exact upper boundary (`escalate_cap + 1`)**: `1/2400` in `train_core` vs `8/100` in `test_adversarial`.
4. **Fixed `POL-01..04` order & single-violation templates**: `0` multi-rule collisions and fixed list order across all 2,400 training rows.

Using a separate deterministic RNG (`seed=4201`), we appended **700 oracle-verified rows** (bringing `train_core` and `train_adaption_upload` to **3,100 rows**) while leaving all 300 `dev_val` and 400 `test_*` rows **100% byte-identical** and verifying zero 8-word overlap and char-5-gram Jaccard < 0.35 across splits. We additionally created **120 diagnostic minimal pairs** (`data/test_counterfactual.jsonl`, `seed=4202`) measuring boundary flips, dynamic manifest cap shifts, rule-order invariance, and English-vs-Hinglish agreement.
