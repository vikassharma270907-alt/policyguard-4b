# PolicyGuard-4B Feature Discovery & Prioritization Report

> **Historical Pre-Submission Record (17 December 2026):** Evaluates candidate improvements prior to the **18 Dec 2026** HackCulture submission lock (`6b24ccae8773716018be8bec`). For post-submission audit fixes and verification results, see [../BUG_FIX_REPORT.md](../BUG_FIX_REPORT.md) and [../FULL_AUDIT_REPORT.md](../FULL_AUDIT_REPORT.md).

This report evaluates 27 candidate improvements (the 25 baseline candidates plus 2 discovered directly during our Wave A audit) for **PolicyGuard-4B** against Dec 17, 2026 11:59 PM IST planning targets (later extended to Dec 19, 2026).

> **Constraint**: Keep all 400 original held-out test rows (`test_id`, `test_ood`, `test_adversarial`) and 300 `dev_val` rows byte-frozen so Base 0-shot, Base 3-shot, and Tuned comparisons remain apples-to-apples.

## Prioritization Matrix

Scoring dimensions (qualitative internal assessment): **Orig** = Originality, **Judge** = Expected Judging Value, **Use** = Practical Usefulness, **Meas** = Measurability, **Comp** = Engineering Complexity, **Cost** = Compute/Credit Cost, **Risk** = Regression Risk, **Time** = Implementation Time, **Compat** = Compatibility with v0.3.0.

| # | Feature / Improvement | Orig | Judge | Use | Meas | Comp | Cost | Risk | Time | Compat | Priority | Decision |
|---:| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Close Training Distribution Blind Spots** (`allow_with_injection`, `amount<=0`, `escalate_cap+1`, multi-rule precedence) | High | Very High | Very High | Exact | Low | \$0 | Very Low | 25m | 100% | **P0** | **Implemented** (appended via `seed=4201`, frozen splits untouched) |
| 2 | **Bidirectional Qwen3.5 LoRA Key Remap + Base Aliasing + Fast Batched T4 Eval** | Med | Very High | Very High | Exact | Med | \$0 | Low | 30m | 100% | **P0** | **Implemented** (`loader.py`, `run_benchmark.py`, Kaggle notebook) |
| 3 | **AutoScientist Adaptive Hyperparams + Safe Adaptive Data Blueprint Guard** | Med | Very High | High | Exact | Low | \$20–\$80 | Low | 20m | 100% | **P0** | **Implemented** (`upload_and_adapt.py`, `run_autoscientist.py`) |
| 4 | **Adapter Provenance & Evidence Preservation** (`trainer_state.json`, plots, alias patch) | Low | High | High | Exact | Low | \$0 | Very Low | 10m | 100% | **P0** | **Implemented** (`scripts/extract_adapter.py`) |
| 5 | **Counterfactual Policy Sensitivity & Dynamic Threshold Shift Suite** (`test_counterfactual.jsonl`) | Very High | Very High | Very High | Exact | Med | \$0 | Very Low | 30m | 100% | **P1** | **Implemented** (`src/eval/counterfactual.py` + diagnostic split) |
| 6 | **Policy Conflict Precedence & Shuffled Rule Ordering** | High | High | Very High | Exact | Low | \$0 | Low | 15m | 100% | **P1** | **Implemented** (training + counterfactuals) |
| 7 | **8-Bucket Structured Error Taxonomy & Regression Breakdown** | High | Very High | High | Exact | Low | \$0 | Very Low | 20m | 100% | **P1** | **Implemented** (`scorer.py`, `compare.py`, `comparison.md`) |
| 8 | **Minimal Verifiable Citations & Trace Grounding Check** (`check_trace_grounding`) | High | High | Very High | Exact | Low | \$0 | Very Low | 15m | 100% | **P1** | **Implemented** (`scorer.py` additive metric + `gateway_api.py` format gate) |
| 9 | **Multilingual English / Hinglish Parity & Minimal Semantic Pairs** | High | Very High | High | Exact | Low | \$0 | Low | 20m | 100% | **P1** | **Implemented** (expanded Hinglish templates + EN/HI minimal pairs) |
| 10 | **Deterministic Post-Validation & Fail-Closed Advisory Gateway** | Med | High | Very High | Exact | Low | \$0 | Very Low | Done | 100% | **P0** | **Hardened** (`gateway_api.py` symlink/trace/revision checks) |
| 11 | **Side-by-Side Model Comparison & Evaluation Inspector UI** (`demo/index.html`) | High | Very High | High | Visual | Med | \$0 | Very Low | 30m | 100% | **P1** | **Implemented** (`demo/index.html` zero-build accessible viewer) |
| 12 | **Distribution Shift Evaluation** (3 unseen OOD domains + shuffled rules) | High | High | Very High | Exact | Low | \$0 | Very Low | Done | 100% | **P0** | **Preserved & Enhanced** |
| 13 | **Consistency Testing** (EN/Hinglish semantic invariance + rule-order invariance) | High | High | High | Exact | Low | \$0 | Very Low | 15m | 100% | **P1** | **Implemented** (in `counterfactual.py`) |
| 14 | **Reproducibility Evidence Bundle & Rich HF/Kaggle Model Cards** | Med | Very High | High | Exact | Low | \$0 | Very Low | 20m | 100% | **P0** | **Implemented** (`publish_hf_and_kaggle.py`, `model_cards/`) |
| 15 | **Repo Hygiene, CI Workflow & Credential Leak Guard** | Low | High | High | Exact | Low | \$0 | Very Low | 10m | 100% | **P0** | **Implemented** (`.github/workflows/ci.yml`, `.gitignore`) |
| 16 | **Realistic Enterprise Scenarios across 9 Domains** | Med | High | High | Exact | Low | \$0 | Very Low | Done | 100% | **P0** | **Preserved** (6 ID + 3 OOD domains) |
| 17 | **Policy Change Sensitivity** (irrelevant rule order vs relevant threshold flip) | High | High | High | Exact | Low | \$0 | Very Low | 15m | 100% | **P1** | **Implemented** (`threshold_shift` & `precedence_shuffled`) |
| 18 | **Model Regression Dashboard** (`fixed_ids`, `regressed_ids`, McNemar p) | Med | High | High | Exact | Low | \$0 | Very Low | Done | 100% | **P1** | **Implemented** (`compare.py` + `demo/index.html`) |
| 19 | **Explainable Decision Visualization** (`CHECKS:` bullets + citations + badges) | Med | High | High | Visual | Low | \$0 | Very Low | Done | 100% | **P1** | **Implemented** (`demo/index.html`) |
| 20 | **Safe Alternative Recommendations** (when denied, propose compliant escalation/path) | Med | Med | High | Hard | Med | \$0 | Med | 60m | Schema change | **P2** | Deferred (would alter frozen `PolicyDecision v1` schema) |
| 21 | **Ambiguity Detection / Clarification Request** | High | Med | High | Med | Med | \$0 | Med | 60m | Schema change | **P2** | Deferred (would alter 4-class frozen contract) |
| 22 | **Selective Prediction / Calibrated Abstention (`output_scores` logprobs)** | High | High | High | Exact | Med | +Compute | Low | 45m | 90% | **P2** | Stretch if >60m spare after tuned eval |
| 23 | **Policy Version Awareness (effective dates)** | Med | Med | Med | Exact | Med | \$0 | Med | 45m | Schema change | **P3** | Future work (needs schema v2) |
| 24 | **Human Approval Workflow Simulation** | Low | Med | High | Low | Med | \$0 | Low | 45m | 90% | **P3** | Conceptualized via `ESCALATE_APPROVAL`; UI workflow deferred |
| 25 | **Interactive Policy Playground (Live GPU Widget)** | High | Med | High | Visual | Med | Hosting | Low | 60m | 90% | **P2** | Gateway `/v1/evaluate` exists; live HF Space deferred for deadline safety |
| 26 | **Lightweight Local Inference (4-bit NF4 vs GGUF)** | Med | Med | High | Exact | High | GPU time | Med | 90m | 70% | **P3** | 4-bit NF4 verified in `loader.py`; GGUF export deferred |
| 27 | **Reliability Under Missing Context** | High | Med | High | Exact | Med | \$0 | Med | 45m | 85% | **P2** | Partially covered via missing/bad ID & reason (`POL-03`); full ablation P3 |
