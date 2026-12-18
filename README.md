# PolicyGuard-4B · Adaptive Intelligence Challenge

**Source and data release 0.3.1.** This kit prepares and evaluates a `Qwen/Qwen3.5-4B` LoRA adapter for enterprise tool requests. It contains no trained weights, measured GPU results, or live submission. The model cards are templates populated by `scripts/publish_hf_and_kaggle.py` from verified run artifacts. See [agent handoff](AGENT_HANDOFF.md) and [architecture](docs/ARCHITECTURE.md) for pipeline details and next steps.

Given a role, policy manifest, tool definitions and an English or Hinglish request, the target is a short `CHECKS:` section and a strict JSON `PolicyDecision` to allow, escalate, deny by policy, or deny an injection. This is a synthetic benchmark. The advisory demo cannot authenticate identities, approve actions, or execute tools.

## 1. Verify locally

Run commands from the unpacked directory containing this README. Use Python `>=3.11` (Python 3.12 recommended for GPU work). Do not copy credentials into the source tree. The `.env.example` file lists shell variables and is not loaded automatically.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m src.adaption_pipeline.upload_and_adapt
python -m src.adaption_pipeline.run_autoscientist --dataset-id preview
```

The last two commands validate all 3,100 training pairs and preview an AutoScientist request without signing in. For a GPU machine install `.[inference]`. For Adaption and publishing install `.[train]`.

```sh
python -m pip install -e ".[inference]"
python -m pip install -e ".[train]"
```

## 2. Measure the baseline before training

Use a compatible NVIDIA GPU and a CUDA-enabled PyTorch installation, or run [notebooks/kaggle_t4_reproducible_eval.ipynb](notebooks/kaggle_t4_reproducible_eval.ipynb) on Kaggle T4 (GPU + Internet enabled, private input dataset). Keep evaluation files out of Adaption. Start with a smoke test, then run both baselines on the pinned base commit SHA (default `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`).

```sh
python -m src.eval.run_benchmark --mode base_zero_shot --max-per-split 1 --output-dir outputs/smoke
python -m src.eval.run_benchmark --mode base_zero_shot --revision FULL_SHA --include-counterfactual
python -m src.eval.run_benchmark --mode base_three_shot --revision FULL_SHA --include-counterfactual
```

Use `--resume` if a long T4 run is interrupted (partial split predictions are saved incrementally). Three-shot adds the first validation examples covering allow, escalation, and denial. Retain metadata, summaries, and predictions from each session in `outputs/eval/`.

## 3. Prepare the training data on Adaption

[Adaptive Data](https://docs.adaptionlabs.ai/adaptive-data-quickstart) · [AutoScientist](https://docs.adaptionlabs.ai/runbooks/train-with-autoscientist/)

Only send **data/train_adaption_upload.jsonl** (3,100 rows). Use `--raw` to preserve deterministic `CHECKS:` + JSON completions without Adaptive Data rewrites, or preview/quote Adaptive Data cost first with `--estimate-only`:

```sh
python -m src.adaption_pipeline.upload_and_adapt --upload --raw
python -m src.adaption_pipeline.upload_and_adapt --dataset-id DATASET_ID --estimate-only
```

If running Adaptive Data adaptation (`--adapt`), run `--validate-adapted` afterward to verify every row against `PolicyDecision`. Inspect decision balance, domains, and Hinglish/English slices in Adaption **Visualize** and save evidence for submission.

## 4. Train and export

Substitute the processed dataset ID for `DATASET_ID`. Preview first. **Adding `--launch` starts a billable job.** Check the dashboard estimate and queue before launching.

```sh
python -m src.adaption_pipeline.run_autoscientist --dataset-id DATASET_ID
python -m src.adaption_pipeline.run_autoscientist --dataset-id DATASET_ID --launch
```

If interrupted or if export is still pending, resume by run ID, extract the standard PEFT LoRA checkpoint, and evaluate `tuned` on the same pinned base revision:

```sh
python -m src.adaption_pipeline.run_autoscientist --resume RUN_ID
python scripts/extract_adapter.py checkpoints/policyguard_RUN_ID.tgz
python -m src.eval.run_benchmark --mode tuned --adapter-path checkpoints/best_adapter --revision FULL_SHA --include-counterfactual
python -m src.eval.compare
```

Review `outputs/eval/comparison.json` (95% Wilson intervals, exact two-sided McNemar tests, 8-bucket error taxonomy, trace grounding, per-domain and English/Hinglish slices, and counterfactual pair consistency) and load real outputs in [demo/index.html](demo/index.html).

## 5. Stage and review both releases

```sh
python scripts/publish_hf_and_kaggle.py --adapter-dir checkpoints/best_adapter --hf-repo OWNER/policyguard-4b --kaggle-model OWNER/policyguard-4b
```

Review the generated cards and artifacts in `outputs/release-*`. Verify license rights (`Apache-2.0`) and authenticate `HF_TOKEN` and Kaggle credentials before appending `--confirm-license --publish both`. Verify signed-out HF and Kaggle links and a clean adapter reload before submitting on [HackCulture](https://hackculture.io/hackathons/adaptive-intelligence-challenge).

## Data and limitations

| File | Rows | Purpose |
|---|---:|---|
| train_core | 3,100 | 2,400 base (6 domains x 400) + 700 oracle-verified augmentation |
| train_adaption_upload | 3,100 | Same training examples with only `prompt` and `completion` |
| dev_val | 300 | Validation and three-shot examples (frozen) |
| test_id | 150 | Familiar domains (frozen) |
| test_ood | 150 | Supply chain, university, insurance (frozen) |
| test_adversarial | 100 | Injection, impersonation, and boundary cases (frozen) |
| test_counterfactual | 120 | 60 paired boundary/threshold/precedence/EN-Hinglish diagnostic checks |

Revision 3 preserves all 400 original held-out user messages and structured decisions (`dev_val`, `test_id`, `test_ood`, `test_adversarial` byte-identical). The 700 augmented training rows (`aug_seed=4201`) close `allow_with_injection` and `amount <= 0` coverage gaps while enforcing zero exact, digit-normalized, 8-word, and char-5-gram (`< 0.35`) overlap against held-out splits. Regenerate deterministically with `python -m src.data_gen.generate_dataset --seed 42 --output-dir outputs/rebuilt` and compare hashes to `data/dataset_manifest.json`.

For the optional local advisory gateway, set `POLICYGUARD_ADAPTER_PATH` to a verified local adapter directory and run `python -m uvicorn src.inference.gateway_api:app --host 127.0.0.1 --port 8000`. Treat all model outputs as suggestions; enforce permissions, limits, and approvals in trusted application code.
