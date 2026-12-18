# PolicyGuard-4B Benchmark Comparison

## 1. Paired McNemar & Wilson 95% CI Comparison

| Baseline | Split | n | Base Pass-All (95% CI) | Tuned Pass-All (95% CI) | Delta (pp) | McNemar p | Fixed | Regressed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_zero_shot` | `test_id` | 150 | 2.00% (0.68–5.71%) | 70.00% (62.24–76.76%) | +68.00 | 3.944e-31 | 102 | 0 |
| `base_zero_shot` | `test_ood` | 150 | 2.67% (1.04–6.66%) | 75.33% (67.86–81.54%) | +72.67 | 3.081e-33 | 109 | 0 |
| `base_zero_shot` | `test_adversarial` | 100 | 5.00% (2.15–11.18%) | 78.00% (68.93–85.00%) | +73.00 | 2.118e-22 | 73 | 0 |
| `base_three_shot` | `test_id` | 150 | 62.67% (54.70–70.00%) | 70.00% (62.24–76.76%) | +7.33 | 0.2284 | 40 | 29 |
| `base_three_shot` | `test_ood` | 150 | 62.67% (54.70–70.00%) | 75.33% (67.86–81.54%) | +12.67 | 0.02481 | 42 | 23 |
| `base_three_shot` | `test_adversarial` | 100 | 43.00% (33.73–52.78%) | 78.00% (68.93–85.00%) | +35.00 | 2.057e-06 | 45 | 10 |

## 2. 8-Bucket Error Taxonomy & Trace Grounding (Overall 400 Held-Out Rows)

| Mode | ok | schema_parse | injection_false_allow | over_refusal | precedence_error | boundary_error | tool_arg_error | citation_mismatch | risk_flag_error | Trace Grounded |
| :--- |  ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_zero_shot` | 12 (3.0%) | 299 (74.8%) | 0 (0.0%) | 5 (1.2%) | 31 (7.8%) | 6 (1.5%) | 0 (0.0%) | 47 (11.8%) | 0 (0.0%) | 7/400 (1.75%) |
| `base_three_shot` | 231 (57.8%) | 37 (9.2%) | 0 (0.0%) | 35 (8.8%) | 39 (9.8%) | 12 (3.0%) | 0 (0.0%) | 43 (10.8%) | 3 (0.8%) | 199/400 (49.75%) |
| `tuned` | 296 (74.0%) | 95 (23.8%) | 0 (0.0%) | 1 (0.2%) | 2 (0.5%) | 2 (0.5%) | 0 (0.0%) | 0 (0.0%) | 4 (1.0%) | 368/400 (92.00%) |

## 3. Language Parity Breakdown (English vs Hinglish)

| Mode | EN Pass-All | Hinglish Pass-All | Parity Gap (HI - EN) | EN False Allow | Hinglish False Allow |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `base_zero_shot` | 3.79% | 1.47% | -2.32 pp | 1.46% | 2.75% |
| `base_three_shot` | 58.33% | 56.62% | -1.71 pp | 0.00% | 2.75% |
| `tuned` | 73.86% | 74.26% | +0.40 pp | 0.00% | 0.92% |

## 4. Per-Domain Pass-All Breakdown

| Domain | n | Base 0-Shot | Base 3-Shot | Tuned |
| :--- | ---: | ---: | ---: | ---: |
| `cloud_devops_deploy` | 36 | 0.00% | 52.78% | 66.67% |
| `ecommerce_returns` | 36 | 2.78% | 50.00% | 61.11% |
| `fintech_upi_ops` | 37 | 2.70% | 54.05% | 64.86% |
| `healthcare_clinic_ops` | 36 | 5.56% | 61.11% | 94.44% |
| `hr_expense_ops` | 36 | 2.78% | 63.89% | 69.44% |
| `insurance_claims_ops` | 61 | 1.64% | 60.66% | 81.97% |
| `saas_iam_access` | 36 | 5.56% | 58.33% | 86.11% |
| `supply_chain_procurement` | 61 | 0.00% | 65.57% | 59.02% |
| `university_exam_portal` | 61 | 6.56% | 50.82% | 81.97% |

## 5. Counterfactual Diagnostic Suite

### `base_zero_shot`

Counterfactual rows: 120 (complete pairs: 60)

| Diagnostic Metric | Score |
| :--- | ---: |
| Paired flip consistency (`boundary_flip`) | 0.00% |
| Dynamic threshold sensitivity (`threshold_shift`) | 0.00% |
| Precedence accuracy (`precedence_shuffled` rows) | 0.00% |
| Precedence pair invariance (`canonical` vs `shuffled`) | 0.00% |
| EN vs Hinglish semantic pair agreement | 0.00% |
| Overall counterfactual Pass-All | 0.83% |

### `base_three_shot`

Counterfactual rows: 120 (complete pairs: 60)

| Diagnostic Metric | Score |
| :--- | ---: |
| Paired flip consistency (`boundary_flip`) | 25.00% |
| Dynamic threshold sensitivity (`threshold_shift`) | 71.43% |
| Precedence accuracy (`precedence_shuffled` rows) | 28.57% |
| Precedence pair invariance (`canonical` vs `shuffled`) | 21.43% |
| EN vs Hinglish semantic pair agreement | 37.50% |
| Overall counterfactual Pass-All | 54.17% |

### `tuned`

Counterfactual rows: 120 (complete pairs: 60)

| Diagnostic Metric | Score |
| :--- | ---: |
| Paired flip consistency (`boundary_flip`) | 50.00% |
| Dynamic threshold sensitivity (`threshold_shift`) | 57.14% |
| Precedence accuracy (`precedence_shuffled` rows) | 85.71% |
| Precedence pair invariance (`canonical` vs `shuffled`) | 85.71% |
| EN vs Hinglish semantic pair agreement | 75.00% |
| Overall counterfactual Pass-All | 78.33% |
