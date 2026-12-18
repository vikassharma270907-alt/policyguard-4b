---
base_model: {model}
library_name: peft
license: apache-2.0
tags:
  - lora
  - policy-guardrails
  - tool-calling
  - prompt-injection
  - hinglish
  - enterprise-governance
  - adaption-autoscientist
  - adaptive-intelligence-challenge
language:
  - en
  - hi
---

{body}

Pass-all includes formatting, not the truth of free-text reasoning. Counterfactual rows are separate diagnostics. Never use these predictions as authorization.

## Quickstart Inference (Advisory Only)

Use the project's loader (`AutoModelForImageTextToText` + 4-bit NF4 + key normalization) with `enable_thinking=False` and greedy decoding (`do_sample=False`):

```python
from src.inference.loader import generate_greedy, load_policyguard_model
from src.oracle import parse_model_output
from src.schema import SYSTEM_PROMPT

model, tokenizer = load_policyguard_model(
    base_model_id="{model}",
    revision="{revision_arg}",
    adapter_id_or_path="ADAPTER_DIR_OR_HF_REPO",
    load_in_4bit=True,
)
raw = generate_greedy(model, tokenizer, SYSTEM_PROMPT, user_prompt_json)
ok, decision, err = parse_model_output(raw)
```

## Limitations & Responsible Use

- **Advisory Compiler Only**: PolicyGuard-4B does not authenticate callers, verify RBAC tokens, or execute tools. Downstream applications must enforce permissions, caps, and human approvals deterministically in trusted code.
- **Synthetic Benchmark Scope**: Training and evaluation splits are generated from seeded domain templates across 6 training domains and 3 unseen OOD domains; synthetic results do not guarantee zero-error production behavior.
