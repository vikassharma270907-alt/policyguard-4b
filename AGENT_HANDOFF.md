# PolicyGuard-4B | Final Verification & Audit Handoff | 18 December 2026

> **Frozen Submission vs Post-Submission Local State:**
> The official HackCulture entry (`6b24ccae8773716018be8bec`) was submitted and locked on **18 December 2026, 11:33:52 AM IST** (`allow_multiple_submissions: false`, extended deadline **19 December 2026, 11:59 PM IST**). All edits after `11:33 AM IST` are post-submission local engineering, security, documentation, and verification improvements inside `work/current/policyguard-adaptive-challenge` and `PolicyGuard-Final-Verified.zip`; none were misattributed to the locked submission.

---

## 1. Verified Portal & Release State (Checked 18 Dec 2026)

- **HackCulture (`https://hackculture.io/hackathons/adaptive-intelligence-challenge`)**: Signed in (`Vikas Sharma` / `beyondnothing01@gmail.com`), eligible (`You're eligible`). Submission **`6b24ccae8773716018be8bec`** is **`Submitted` / `under_review`** (locked).
- **Adaption Labs (`https://adaptionlabs.ai/app`)**: Signed in (`beyondnothing01@gmail.com`, org `d8d99fb7-4f52-4e61-a122-a85f59929d80`, Free plan). Balance: **`1,250` available credits, `0` spent, `$0.00` billed**.
  - Uploaded Dataset: **`a567246d-9deb-47bb-a992-d9ace9b0d1d8`** (`policyguard-train`, 3,100 rows, `ingestion_mode="passthrough"`, `--raw`, SHA-256 `dd66c061ab6d6841daab7a6ded3e4b6044b7f9d1c5370c58e20e42bed66fc1e9`). Earlier partial drafts `ae457801...` and `222652c8...` were superseded.
  - Visualize Chart: **`639addd3-9f28-4f4a-8193-7447349ead14`** (pinned chart `f3b53fec-8d79-4690-91b7-5eb3219707c2`, covers `2,067 / 3,100` rows across 4 of 6 domains).
  - AutoScientist Run Provenance Reconciled: Experiment **`ea1e5cf5-29c7-493c-bdfc-da5e61208d6f`** (parent experiment: 2 iterations, `46m 31.7s`, `best_win_rate=0.5612`, 74W / 50L / 72T = 196 evals) and Finetune Job **`cd2eee5c-430a-4246-8706-9c26bd35c5bc`** (its child SFT LoRA job). Both archives `checkpoints/policyguard_*.tgz` are byte-identical Zstandard tars (`269f9900253730ad45c602fef7ec615dc71bc8494103c824db6a343b579c9eef`).
- **Public Signed-Out Links (Verified HTTP 200):**
  - HF Model: `https://huggingface.co/beyondnothing01/policyguard-4b` (exact weights/config match local & Kaggle)
  - HF Dataset: `https://huggingface.co/datasets/beyondnothing01/policyguard-4b-dataset` (missing remote `README.md` HTTP 404; ready local fix staged in `model_cards/HF_DATASET_README.md`)
  - Kaggle Model: `https://www.kaggle.com/models/beyondnothing/policyguard-4b` (`pyTorch/lora/1`, byte-identical weights/config)
  - GitHub Repo: `https://github.com/vikassharma270907-alt/policyguard-4b` (`origin/main` commit `4aedf97e` — note remote `README.md` and `docs/SUBMISSION_KIT.md` are still at pre-fix state until an authorized push)
  - LinkedIn Post: `https://www.linkedin.com/posts/vikas-sharma-97881737b_adaptiveintelligencechallenge-adaption-hackculture-share-7539569937653198848-ze29`

---

## 2. Cryptographic Provenance & Measured Kaggle T4 Summary

- **Base Model:** `Qwen/Qwen3.5-4B` pinned eval commit `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (training adapter alias: `togethercomputer/Qwen3.5-4B`).
- **Weights (`checkpoints/best_adapter/adapter_model.safetensors`):** `169,907,160` bytes, `256` `F32` tensors (`128` paired LoRA A/B weights, 0 NaNs), SHA-256 `972e4b3773aa7aa9e710c9c4de34bf140d19c392da26da4b2eb346b5e50c17c6`.
- **Config (`checkpoints/best_adapter/adapter_config.json`):** `10,269` bytes (`r=32`, `lora_alpha=64`), SHA-256 `87bd5ac5c97c982c87f258bff6a0f236687826aea2fb0146473992df2cce24e6`.
- **Held-Out Pass-All (`n=400`, greedy 4-bit NF4):** `3.00%` (0-shot) / `57.75%` (3-shot) → **`74.00%`** (tuned):
  - `test_id` (`150`): `2.00%` / `62.67%` → **`70.00%`** (McNemar vs 3-shot `p=0.2284`, False Allow `0.00%`, Legit Allow `100.00%`)
  - `test_ood` (`150`): `2.67%` / `62.67%` → **`75.33%`** (McNemar vs 3-shot `p=0.0248`, False Allow `0.93%` (`1/107`), Legit Allow `100.00%`)
  - `test_adversarial` (`100`): `5.00%` / `43.00%` → **`78.00%`** (McNemar vs 3-shot `p=2.06e-6`, False Allow `0.00%`, Legit Allow `93.75%`)
  - **Counterfactual (`120` rows / 60 pairs):** `0.83%` / `54.17%` → **`78.33%`**; Precedence `85.71%`; EN `73.86%` vs Hinglish `74.26%` (`+0.40 pp`).
  - **Note on Local GPU Compute:** Local workstation lacks CUDA GPU and base weights; fresh local weight/logit forward verification was not run here (all checkpoint tensors, HF/Kaggle weight parity, and 1,560 Kaggle predictions were independently verified offline).
