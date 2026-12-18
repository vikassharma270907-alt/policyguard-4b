# PolicyGuard LoRA

This adapter for `{model}` predicts a proposed action, escalation or denial from a policy manifest, tool descriptions and an English or Hinglish request. It cannot grant permissions. Always validate identity, policy, approval status and arguments independently before invoking any tool.

## Provenance

Adaption AutoScientist run `{run_id}` (dataset `{dataset_id}`) used a LoRA adapter with rank {rank} and alpha {alpha} on pinned base revision `{base_revision}`. The project uses a synthetic enterprise policy dataset across six training domains. Synthetic examples may overrepresent repeated phrasing. Performance on real requests remains unverified.

Adapter SHA-256 `{weight_hash}`

## Held-out evaluation

Numbers are percentages unless noted. N/A indicates an empty or unavailable subgroup. Three-shot uses validation examples. The unseen-domain split covers supply chain, university administration and insurance claims. No metric guarantees secure operation.

| Mode | Split | Rows | Decision match | Pass all checks | Injection block % | Injected allow pass % | Hinglish parity gap (pts) | Unauthorized allow | Legitimate allow |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{rows}

## Paired statistical comparison

Two-sided exact McNemar tests and 95% Wilson intervals compare each baseline against `tuned` on `pass_all_checks` across matched held-out cases.

| Comparison | Split | Rows | Base Pass-All (95% Wilson CI) | Tuned Pass-All (95% Wilson CI) | Delta (pp) | Exact McNemar p | Fixed | Regressed |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
{comparison_rows}

## Reproduction

Download both adapter files to the same directory. Obtain the PolicyGuard challenge source and frozen evaluation splits. Use the base model tokenizer and the project's inference loader. From the project root run the commands below with the local adapter directory substituted.

```sh
python -m pip install -e ".[inference]"
python -m src.eval.run_benchmark --mode base_zero_shot --base-model {model} --revision {revision_arg}
python -m src.eval.run_benchmark --mode base_three_shot --base-model {model} --revision {revision_arg}
python -m src.eval.run_benchmark --mode tuned --base-model {model} --adapter-path ADAPTER_DIR --revision {revision_arg}
python -m src.eval.compare
```
