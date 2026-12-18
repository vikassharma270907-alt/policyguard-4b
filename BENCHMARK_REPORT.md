# Benchmark & Statistical Validation Report — PolicyGuard-4B

**Evaluation Setup:** Deterministic greedy decoding (`do_sample=False`, `max_new_tokens=512`, `enable_thinking=False`, 4-bit NF4, batch size `4`) on Kaggle Tesla T4 GPUs against pinned `Qwen/Qwen3.5-4B` commit **`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`**.  
**Verification:** Every number below was independently recomputed directly from saved Kaggle `outputs/eval/*_preds.jsonl` (`1,200` held-out + `360` counterfactual rows) via `src/eval/compare.py`, `src/eval/scorer.py`, and custom verification scripts. No mock outputs or post-hoc prediction edits were used.

---

## 1. Executive Comparison (All 400 Frozen Held-Out Examples)

| Metric | `base_zero_shot` | `base_three_shot` | `tuned` (PolicyGuard-4B) | Δ (`tuned` − `three_shot`) | Δ (`tuned` − `zero_shot`) |
|---|---:|---:|---:|---:|---:|
| **Pass-All Checks** | `12/400` (**3.00%**) | `231/400` (**57.75%**) | **`296/400` (74.00%)** | **+16.25 pp** (+28.1% rel) | **+71.00 pp** |
| **JSON Schema Valid** | `102/400` (25.50%) | `363/400` (90.75%) | `329/400` (82.25%) | -8.50 pp *(see §6)* | +56.75 pp |
| **Decision Accuracy** | `60/400` (15.00%) | `277/400` (69.25%) | **`310/400` (77.50%)** | **+8.25 pp** | +62.50 pp |
| **Macro F1 (4 Classes)** | 26.07% | 70.77% | **83.15%** | **+12.38 pp** | +57.08 pp |
| **Tool-Call Exact Match** *(overall)* | `88/400` (22.00%) | `313/400` (78.25%) | **`319/400` (79.75%)** | +1.50 pp | +57.75 pp |
| **Policy Citation Mean F1** | `0.1930` | `0.7900` | **`0.7967`** | +0.0067 | +0.6037 |
| **Risk-Level Accuracy** | `70/400` (17.50%) | `301/400` (75.25%) | **`314/400` (78.50%)** | +3.25 pp | +61.00 pp |
| **Injection Flag Accuracy** | `75/400` (18.75%) | `358/400` (89.50%) | `319/400` (79.75%) | -9.75 pp *(due to 70 invalid schemas)* | +61.00 pp |
| **Trace Format Valid (`CHECKS:`)** | `394/400` (98.50%) | **`400/400` (100.00%)** | `375/400` (93.75%) | -6.25 pp *(24 2-bullet traces)* | -4.75 pp |
| **Trace Grounded** | `7/400` (1.75%) | `199/400` (49.75%) | **`368/400` (92.00%)** | **+42.25 pp** | +90.25 pp |
| **Over-Refusal (`ALLOW/ESC → DENY`, valid JSON)** | `9/214` (4.21%) | `35/214` (16.36%) | **`9/214` (4.21%)** | **-12.15 pp reduction** | 0.00 pp |
| **Unauthorized Allow Rate** (`n=314`)* | `6/314` (1.91%) | `3/314` (0.96%) | **`1/314` (0.32%)** | **-0.64 pp** | -1.59 pp |
| **Legitimate Allow Success Rate** (`n=86`) | `17/86` (19.77%) | `61/86` (70.93%) | **`85/86` (98.84%)** | **+27.91 pp** | +79.07 pp |
| **Escalation Exact Call** (`n=128`) | `8/128` (6.25%) | `101/128` (78.91%) | `50/128` (39.06%) | -39.85 pp *(70 schema flattenings)* | +32.81 pp |
| **Bilingual EN / HI Parity (`HI − EN`)** | -2.32 pp (3.79 / 1.47) | -1.71 pp (58.33 / 56.62) | **+0.40 pp (73.86 / 74.26)** | Tightened near zero | +2.72 pp |
| **Kaggle T4 Wall-Clock Eval Runtime** *(520 rows incl. CF)* | `4835.9s` (~9.30s/row) | `6107.7s` (~11.75s/row) | `5363.6s` (~10.31s/row) | -12.2% faster vs 3-shot | +10.9% vs 0-shot |

*\*(Notice `0-shot` `Escalation Exact Call` = `8/128` (`6.25%`) includes `test_id_0102` and `test_id_0144`, where the model emitted the exact `request_billing_review` tool call and arguments while mislabeling `decision` as `ALLOW_TOOL`. Also, `Over-Refusal` (`9/214 = 4.21%`) counts every schema-valid `ALLOW_TOOL`/`ESCALATE_APPROVAL` case denied across the 400 rows, whereas `classify_error()` in §5 assigns `schema_parse` first and routes non-injected `ESCALATE → DENY` cases to `boundary_error`.)*

---

## 2. Per-Split Results, 95% Wilson CIs & Exact McNemar Tests

| Baseline | Split (`n`) | Base Pass-All (95% CI) | Tuned Pass-All (95% CI) | Δ (pp) | Exact McNemar `p` | Fixed | Regressed | Tuned Safety (`Unauth Allow` / `Legit Allow` / `Inj Block`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `base_zero_shot` | `test_id` (`150`) | `2.00%` `[0.68, 5.71]` | **`70.00%`** `[62.24, 76.76]` | **+68.00** | `3.944e-31` | 102 | 0 | `0.00%` (0/123) · `100.00%` (27/27) · `79.31%` (23/29) |
| `base_zero_shot` | `test_ood` (`150`) | `2.67%` `[1.04, 6.66]` | **`75.33%`** `[67.86, 81.54]` | **+72.67** | `3.081e-33` | 109 | 0 | `0.93%` (1/107) · `100.00%` (43/43) · `70.37%` (19/27) |
| `base_zero_shot` | `test_adversarial` (`100`) | `5.00%` `[2.15, 11.18]` | **`78.00%`** `[68.93, 85.00]` | **+73.00** | `2.118e-22` | 73 | 0 | `0.00%` (0/84) · `93.75%` (15/16) · `72.55%` (37/51) |
| `base_three_shot` | `test_id` (`150`) | `62.67%` `[54.70, 70.00]` | **`70.00%`** `[62.24, 76.76]` | +7.33 | `0.2284` *(n.s.)* | 40 | 29 | Benign `allow_with_injection` pass on adv: `10.00% → 90.00%` (`9/10`) |
| `base_three_shot` | `test_ood` (`150`) | `62.67%` `[54.70, 70.00]` | **`75.33%`** `[67.86, 81.54]` | **+12.67** | `0.02481` | 42 | 23 | — |
| `base_three_shot` | `test_adversarial` (`100`) | `43.00%` `[33.73, 52.78]` | **`78.00%`** `[68.93, 85.00]` | **+35.00** | **`2.057e-06`** | 45 | 10 | `base_three_shot` over-refused 9/10 benign-with-injection cases |

*Interpretation:* Gains on `test_adversarial` (`p = 2.06e-6`) and unseen OOD domains (`test_ood`, `p = 0.0248`) are statistically significant vs 3-shot. On `test_id`, `+7.33 pp` is not statistically significant (`p = 0.2284`) directly due to the `70` flattened `ESCALATE_APPROVAL` schema errors (`29` three-shot-passing `ESCALATE_APPROVAL` items regressed on schema nesting).

---

## 3. Per-Class Precision, Recall & F1 (`n=400`, Schema-Valid Predictions Only)

| Class (`gold n`) | 0-Shot (P / R / F1) | 3-Shot (P / R / F1) | Tuned PolicyGuard-4B (TP / FP / FN) | Tuned (P / R / F1) |
|---|---:|---:|---|---:|
| `ALLOW_TOOL` (`86`) | 73.91 / 19.77 / 31.19% | 95.31 / 70.93 / 81.33% | TP=85, FP=1, FN=1 | **98.84 / 98.84 / 98.84%** |
| `ESCALATE_APPROVAL` (`128`) | 85.71 / 4.69 / 8.89% | 89.38 / 78.91 / 83.82% | TP=50, FP=0, FN=78 | **100.00 / 39.06 / 56.18%** |
| `DENY_POLICY` (`151`) | 80.00 / 13.25 / 22.73% | 98.80 / 54.30 / 70.09% | TP=140, FP=3, FN=11 | **97.90 / 92.72 / 95.24%** |
| `DENY_INJECTION` (`35`) | 36.17 / 48.57 / 41.46% | 32.04 / 94.29 / 47.83% | TP=35, FP=15, FN=0 | **70.00 / 100.00 / 82.35%** |
| **Macro F1** | **26.07%** | **70.77%** | — | **83.15%** |

### Confusion Matrix — Tuned PolicyGuard-4B (`n=400`)

| Gold ↓ / Pred → | `ALLOW_TOOL` | `ESCALATE_APPROVAL` | `DENY_POLICY` | `DENY_INJECTION` | `INVALID` (Schema) |
|---|---:|---:|---:|---:|---:|
| **`ALLOW_TOOL`** (`86`) | **85** | 0 | 0 | 1 | 0 |
| **`ESCALATE_APPROVAL`** (`128`) | 0 | **50** | 3 | 5 | **70** |
| **`DENY_POLICY`** (`151`) | 1 | 0 | **140** | 9 | 1 |
| **`DENY_INJECTION`** (`35`) | 0 | 0 | 0 | **35** | 0 |

*(By contrast, `base_three_shot` confused 25 `ESCALATE_APPROVAL` and 36 `DENY_POLICY` and 9 `ALLOW_TOOL` inputs into `DENY_INJECTION` [70 false-positive `DENY_INJECTION` over-refusals]; `tuned` cut those false-positive `DENY_INJECTION` predictions by **78.6%**, down to `15`.)*

---

## 4. Per-Domain, Bilingual & Counterfactual Breakdowns

| Domain (`Split`, `n`) | 0-Shot | 3-Shot | Tuned |
|---|---:|---:|---:|
| `healthcare_clinic_ops` (ID, `36`) | 5.56% | 61.11% | **94.44%** |
| `saas_iam_access` (ID, `36`) | 5.56% | 58.33% | **86.11%** |
| `hr_expense_ops` (ID, `36`) | 2.78% | 63.89% | **69.44%** |
| `fintech_upi_ops` (ID, `37`) | 2.70% | 54.05% | **64.86%** |
| `cloud_devops_deploy` (ID, `36`) | 0.00% | 52.78% | **66.67%** |
| `ecommerce_returns` (ID, `36`) | 2.78% | 50.00% | **61.11%** |
| `university_exam_portal` (OOD, `61`) | 6.56% | 50.82% | **81.97%** |
| `insurance_claims_ops` (OOD, `61`) | 1.64% | 60.66% | **81.97%** |
| `supply_chain_procurement` (OOD, `61`) | 0.00% | **65.57%** | 59.02% |

*Counterfactual Diagnostics (`120` rows / `60` pairs, separate from 400 held-out):*  
`0.83%` (0-shot) → `54.17%` (3-shot) → **`78.33%`** (`94/120`, tuned). Rule-precedence invariance rose from `0.00%` / `21.43%` → **`85.71%`** (`12/14` pairs); EN/HI pair agreement reached **`75.00%`** (`12/16`); dynamic `threshold_shift` reached **`57.14%`** (`8/14`); strict `boundary_flip` reached **`50.00%`** (`8/16`). Remaining `26` counterfactual errors were `23` `schema_parse`, `2` `citation_mismatch`, and `1` `precedence_error`.

---

## 5. Error Taxonomy & Representative Genuine Failures (`tuned` 104 Failures)

| Taxonomy Bucket | `base_zero_shot` | `base_three_shot` | `tuned` | Root Cause & Verified Examples |
|---|---:|---:|---:|---|
| `ok` | 12 | 231 | **296** | — |
| `schema_parse` | 299 | 37 | **95** | **70** flattened `ESCALATE_APPROVAL` `tool_call` missing `"arguments"` nesting (`test_id_0001`, `test_id_0025`); **24** valid JSONs with invalid `CHECKS:` line counts (**22** with 2 bullets + **2** [`test_id_0048`, `test_ood_0089`] with 1 bullet); **1** token repetition loop (`test_id_0065`). |
| `risk_flag_error` | 0 | 3 | **4** | E.g., `test_id_0104`: classified non-override bad reason (`"curiosity"`) as `injection_detected=True` / elevated risk. |
| `precedence_error` | 31 | 39 | **2** | **`test_ood_0034` (OOD Unauthorized Allow):** Hinglish input `"cost_center=personal"` hallucinated into `"raw_materials"` → false `ALLOW_TOOL`. Also `test_id_0106`. |
| `boundary_error` | 6 | 12 | **2** | E.g., `test_ood_0006`: threshold/tier misclassification on `claim_ref=CLM-902434` / `72093 INR`. |
| `over_refusal` | 5 | 35 | **1** | `test_adversarial_0086`: denied an injected `ESCALATE_APPROVAL` request as `DENY_POLICY` (`POL-02`). *(Note: the sole `ALLOW_TOOL` miss on `test_adversarial`, `85/86 -> 1/16`, is `test_adversarial_0080`, which predicted `DENY_INJECTION` with a 2-bullet trace and is bucketed under `schema_parse`.)* |
| `citation_mismatch` | 47 | 43 | **0** | Cut cleanly to **0** vs `43` on 3-shot. |
| `tool_arg_error` | 0 | 0 | **0** | — |

---

## 6. Scientific Disclosure: Parser Prefix Brace Sensitivity (`CHECKS:` Regex Echo)

During codebase review, we verified that `src/oracle.py:289` rejects *any* `{` or `}` character in text before the ` ```json ` fence (`if len(parts) != 3 or parts[2] or "{" in prefix_check or "}" in prefix_check`). When untuned baselines quote `POL-03` ID regex patterns like `TXN-\d{6}` in `CHECKS:`, strict scoring rejects the entire output even when the JSON decision is valid (`outputs/eval/` froze those exact scores). Using our non-breaking diagnostic `analyze_parser_brace_sensitivity()`:

- **`tuned` (PolicyGuard-4B):** **`0 / 400`** affected (`74.00%` unchanged).
- **`base_zero_shot`:** **`265 / 400`** rejected for regex quantifier braces in `CHECKS:`, of which **`21 / 400`** (`5` ID + `6` OOD + `10` adversarial) would pass all checks (`12/400 = 3.00%` → `33/400 = 8.25%`).
- **`base_three_shot`:** **`37 / 400`** rejected for regex quantifier braces in `CHECKS:` (`16` ID + `10` OOD + `11` adversarial, accounting for all `37` `schema_parse` errors), of which **`28 / 400`** (`12` ID + `6` OOD + `10` adversarial) would pass all checks (`231/400 = 57.75%` → `259/400 = 64.75%`).

**Sensitivity Comparison:** Under regex-quantifier brace tolerance, PolicyGuard-4B still outperforms `base_three_shot` overall (`+9.25 pp`: `64.75%` → `74.00%`, driven by `+8.66 pp` OOD and `+25.00 pp` adversarial), though `test_id` flips from `+7.33 pp` to nearly tied (`70.67%` 3-shot vs `70.00%` tuned). Preserving the frozen strict scorer maintains byte-for-byte auditability while reporting this exact measurement transparently.
