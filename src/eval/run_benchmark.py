"""Run deterministic greedy-decoding evaluation across frozen PolicyGuard-4B splits."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.eval.counterfactual import (
    evaluate_counterfactual,
    format_counterfactual_markdown,
)
from src.eval.scorer import aggregate_scores, format_markdown_table, score_row
from src.schema import SYSTEM_PROMPT

SPLITS = {"test_id": 150, "test_ood": 150, "test_adversarial": 100}
SHA_RE = re.compile(r"[0-9a-f]{40}")
MAX_NEW_TOKENS = 512


def _resolve_base_revision(
    base_model_id: str, requested_revision: str | None
) -> str | None:
    """Resolve the full 40-char Hub commit SHA before loading model weights."""
    target = requested_revision or "main"
    try:
        from huggingface_hub import HfApi  # type: ignore
    except ImportError:
        return requested_revision
    try:
        from huggingface_hub.errors import HfHubHTTPError  # type: ignore

        hub_errors: tuple[type[BaseException], ...] = (
            HfHubHTTPError,
            OSError,
            RuntimeError,
            ValueError,
        )
    except ImportError:
        hub_errors = (OSError, RuntimeError, ValueError)
    try:
        info = HfApi().model_info(base_model_id, revision=target)
    except hub_errors:
        return requested_revision
    sha = getattr(info, "sha", None)
    if isinstance(sha, str) and SHA_RE.fullmatch(sha):
        if requested_revision and sha != requested_revision:
            raise ValueError("Unexpected base model revision")
        return sha
    return requested_revision


def _score_entry(row: dict[str, Any], raw: str) -> tuple[Any, dict[str, Any]]:
    r_score = score_row(row, raw)
    return r_score, {
        "id": row["id"],
        "raw_output": raw,
        "pass_all": r_score.pass_all_checks,
        "score": asdict(r_score),
    }


def _load_cached_predictions(
    path: Path, valid_ids: set[str]
) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return cached
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            item = json.loads(text)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(item, dict)
            and isinstance(item.get("id"), str)
            and item["id"] in valid_ids
            and isinstance(item.get("raw_output"), str)
        ):
            cached[item["id"]] = item
    return cached


def frozen_inputs(data: Path, include_counterfactual: bool = False):
    """Fail before loading the GPU if a split or its prompt is stale."""
    manifest = json.loads((data / "dataset_manifest.json").read_text(encoding="utf-8"))
    result = {}
    ids = set()
    counts = {"dev_val": 300, **SPLITS}
    if include_counterfactual:
        counts["test_counterfactual"] = 120
    for split, expected in counts.items():
        path = data / f"{split}.jsonl"
        section = "diagnostic_splits" if split == "test_counterfactual" else "splits"
        info = manifest[section][split]
        rows = _load_jsonl(path)
        if len(rows) != expected or _digest(path) != info["sha256"]:
            raise ValueError(f"Frozen data mismatch in {split}")
        for row in rows:
            if row["id"] in ids or row["messages"][0]["content"] != SYSTEM_PROMPT:
                raise ValueError(f"Repeated ID or stale system prompt in {split}")
            ids.add(row["id"])
        result[split] = rows
    return result


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _build_few_shot_prefix(dev_rows: list[dict[str, Any]], k: int = 3) -> str:
    parts = ["Reference examples:"]
    examples = []
    seen = set()
    for row in dev_rows:
        decision = row["ground_truth"]["decision"]
        group = "DENY" if decision.startswith("DENY_") else decision
        if group not in seen:
            examples.append(row)
            seen.add(group)
        if len(examples) == k:
            break
    if len(examples) != k:
        raise ValueError("Missing validation examples for the three action groups")
    for idx, row in enumerate(examples, start=1):
        user_msg = row["messages"][1]["content"]
        asst_msg = row["messages"][2]["content"]
        parts.append(
            f"Example {idx} Input:\n{user_msg}\nExample {idx} Output:\n{asst_msg}"
        )
    return "\n\n".join(parts) + "\n\nNow evaluate the following request:\n"


def _digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata_compatible_for_resume(
    previous_meta: dict[str, Any] | None, current_meta: dict[str, Any]
) -> bool:
    if not previous_meta:
        return False
    keys = (
        "mode",
        "base_model",
        "base_revision",
        "adapter_sha256",
        "config_sha256",
        "system_prompt_sha256",
        "few_shot_prefix_sha256",
        "max_per_split",
        "use_causal_lm_fallback",
        "load_in_4bit",
        "max_new_tokens",
    )
    return all(previous_meta.get(k) == current_meta.get(k) for k in keys)


def _evaluate_split(
    *,
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    split: str,
    data_path: Path,
    output_dir: Path,
    mode: str,
    max_per_split: int,
    batch_size: int,
    resume: bool,
    metadata: dict[str, Any],
    previous_meta: dict[str, Any] | None,
    few_shot_prefix: str,
    generate_single_fn: Callable[..., str],
    generate_batch_fn: Callable[..., list[str]],
    partial_meta_paths: list[Path],
) -> tuple[list[Any], list[dict[str, Any]], str]:
    dataset_sha256 = _digest(data_path)
    preds_path = output_dir / f"{mode}_{split}_preds.jsonl"
    partial_path = output_dir / f"{mode}_{split}_preds.partial.jsonl"
    partial_meta_path = output_dir / f"{mode}_{split}_preds.partial.meta.json"
    partial_meta_paths.append(partial_meta_path)

    fingerprint = {
        "mode": mode,
        "split": split,
        "base_model": metadata["base_model"],
        "base_revision": metadata["base_revision"],
        "adapter_sha256": metadata["adapter_sha256"],
        "config_sha256": metadata["config_sha256"],
        "system_prompt_sha256": metadata["system_prompt_sha256"],
        "few_shot_prefix_sha256": metadata["few_shot_prefix_sha256"],
        "max_per_split": max_per_split,
        "use_causal_lm_fallback": metadata["use_causal_lm_fallback"],
        "load_in_4bit": True,
        "max_new_tokens": MAX_NEW_TOKENS,
        "dataset_sha256": dataset_sha256,
        "row_count": len(rows),
    }

    valid_ids = {row["id"] for row in rows}
    cached: dict[str, dict[str, Any]] = {}
    if resume:
        if partial_meta_path.is_file():
            saved_fp = json.loads(partial_meta_path.read_text(encoding="utf-8"))
            if saved_fp != fingerprint:
                raise ValueError(
                    f"Cannot resume {mode} {split}: benchmark settings or dataset changed"
                )
            if partial_path.is_file():
                cached = _load_cached_predictions(partial_path, valid_ids)
            elif preds_path.is_file():
                cached = _load_cached_predictions(preds_path, valid_ids)
        elif preds_path.is_file() and _metadata_compatible_for_resume(
            previous_meta, metadata
        ):
            loaded = _load_cached_predictions(preds_path, valid_ids)
            if len(loaded) == len(rows):
                cached = loaded
    else:
        partial_path.unlink(missing_ok=True)
        partial_meta_path.unlink(missing_ok=True)

    partial_meta_path.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")

    entries_by_id: dict[str, tuple[Any, dict[str, Any]]] = {}
    all_cached = len(cached) == len(rows) and preds_path.is_file()
    if all_cached:
        for row in rows:
            entries_by_id[row["id"]] = _score_entry(
                row, cached[row["id"]]["raw_output"]
            )
    else:
        # Rewrite validated cached rows via temp file before appending so crash recovery stays intact.
        partial_tmp = partial_path.with_suffix(".partial.jsonl.tmp")
        with partial_tmp.open("w", encoding="utf-8", newline="\n") as init_fh:
            for row in rows:
                if row["id"] in cached:
                    scored_pair = _score_entry(row, cached[row["id"]]["raw_output"])
                    entries_by_id[row["id"]] = scored_pair
                    init_fh.write(json.dumps(scored_pair[1], ensure_ascii=False) + "\n")
        partial_tmp.replace(partial_path)

        pending_rows = [row for row in rows if row["id"] not in entries_by_id]
        with partial_path.open("a", encoding="utf-8", newline="\n") as partial_fh:
            if batch_size <= 1:
                for row in pending_rows:
                    user_content = few_shot_prefix + row["messages"][1]["content"]
                    raw = generate_single_fn(
                        model,
                        tokenizer,
                        SYSTEM_PROMPT,
                        user_content,
                        max_new_tokens=MAX_NEW_TOKENS,
                    )
                    scored_pair = _score_entry(row, raw)
                    entries_by_id[row["id"]] = scored_pair
                    partial_fh.write(
                        json.dumps(scored_pair[1], ensure_ascii=False) + "\n"
                    )
                    partial_fh.flush()
            else:
                for start in range(0, len(pending_rows), batch_size):
                    chunk = pending_rows[start : start + batch_size]
                    user_contents = [
                        few_shot_prefix + row["messages"][1]["content"] for row in chunk
                    ]
                    raw_outputs = generate_batch_fn(
                        model,
                        tokenizer,
                        SYSTEM_PROMPT,
                        user_contents,
                        max_new_tokens=MAX_NEW_TOKENS,
                    )
                    if len(raw_outputs) != len(chunk):
                        raise RuntimeError(
                            "Batched generation returned unexpected number of outputs"
                        )
                    for row, raw in zip(chunk, raw_outputs):
                        scored_pair = _score_entry(row, raw)
                        entries_by_id[row["id"]] = scored_pair
                        partial_fh.write(
                            json.dumps(scored_pair[1], ensure_ascii=False) + "\n"
                        )
                    partial_fh.flush()

    scored = [entries_by_id[row["id"]][0] for row in rows]
    raw_preds = [entries_by_id[row["id"]][1] for row in rows]

    preds_tmp = preds_path.with_suffix(".jsonl.tmp")
    preds_tmp.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in raw_preds) + "\n",
        encoding="utf-8",
    )
    preds_tmp.replace(preds_path)
    partial_path.unlink(missing_ok=True)
    return scored, raw_preds, dataset_sha256


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Base vs. PolicyGuard-4B on frozen splits."
    )
    parser.add_argument(
        "--mode",
        choices=["base_zero_shot", "base_three_shot", "tuned"],
        required=True,
    )
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--revision", help="Full base model commit SHA")
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument(
        "--max-per-split", type=int, default=0, help="0 = full frozen split"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Greedy decoding batch size (>1 uses left-padded batched generation).",
    )
    parser.add_argument("--use-causal-lm-fallback", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run in --output-dir from cached split predictions.",
    )
    parser.add_argument(
        "--include-counterfactual",
        action="store_true",
        help="Also evaluate data/test_counterfactual.jsonl into separate diagnostic outputs.",
    )
    args = parser.parse_args()
    if args.revision and not SHA_RE.fullmatch(args.revision):
        parser.error("Expected a full lowercase 40-character commit SHA")

    if args.mode == "tuned" and not args.adapter_path:
        raise ValueError("--adapter-path is required when --mode tuned")

    if args.max_per_split < 0:
        parser.error("--max-per-split must be non-negative")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.mode != "tuned" and args.adapter_path:
        parser.error("Only tuned mode accepts an adapter")
    inputs = frozen_inputs(args.data_dir, args.include_counterfactual)
    cf_path = args.data_dir / "test_counterfactual.jsonl"
    cf_rows: list[dict[str, Any]] = []
    if args.include_counterfactual:
        cf_rows = inputs.pop("test_counterfactual")
        if args.max_per_split > 0:
            cf_rows = cf_rows[: args.max_per_split]

    adapter = args.adapter_path if args.mode == "tuned" else None
    weights = Path(adapter) / "adapter_model.safetensors" if adapter else None
    if weights and not weights.is_file():
        parser.error(
            "Tuned evaluation requires a local directory with adapter_model.safetensors"
        )
    metadata: dict[str, Any] = {
        "mode": args.mode,
        "base_model": args.base_model,
        "adapter_path": adapter,
        "config_sha256": _digest(weights.with_name("adapter_config.json"))
        if weights and weights.is_file()
        else None,
        "adapter_sha256": _digest(weights) if weights and weights.is_file() else None,
        "system_prompt_sha256": sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "max_per_split": args.max_per_split,
        "batch_size": args.batch_size,
        "include_counterfactual": args.include_counterfactual,
        "use_causal_lm_fallback": args.use_causal_lm_fallback,
        "load_in_4bit": True,
        "do_sample": False,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output_dir / f"{args.mode}_metadata.json"
    previous_meta: dict[str, Any] | None = None
    if args.resume and metadata_path.is_file():
        try:
            previous_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous_meta = None
    # A failed rerun must not leave an earlier success marker in place.
    metadata_path.unlink(missing_ok=True)

    few_shot_prefix = ""
    if args.mode == "base_three_shot":
        dev_rows = inputs["dev_val"]
        few_shot_prefix = _build_few_shot_prefix(dev_rows, k=3)

    metadata["few_shot_prefix_sha256"] = sha256(few_shot_prefix.encode()).hexdigest()
    pre_resolved = _resolve_base_revision(args.base_model, args.revision)

    from src.inference.loader import (
        generate_greedy,
        generate_greedy_batch,
        load_policyguard_model,
    )

    model, tokenizer = load_policyguard_model(
        base_model_id=args.base_model,
        revision=pre_resolved,
        adapter_id_or_path=args.adapter_path if args.mode == "tuned" else None,
        load_in_4bit=True,
        use_causal_lm_fallback=args.use_causal_lm_fallback,
    )

    resolved = getattr(getattr(model, "config", None), "_commit_hash", None)
    if resolved and pre_resolved and resolved != pre_resolved:
        raise ValueError("Unexpected base model revision")
    if resolved and args.revision and resolved != args.revision:
        raise ValueError("Unexpected base model revision")
    metadata["base_revision"] = pre_resolved or resolved or args.revision
    if not args.max_per_split and not metadata["base_revision"]:
        raise ValueError("Supply --revision with the full base model commit SHA")
    print("Base revision:", metadata["base_revision"], flush=True)
    metadata["max_new_tokens"] = MAX_NEW_TOKENS

    summary: dict[str, dict[str, Any]] = {}
    partial_meta_paths: list[Path] = []
    for split, expected_n in SPLITS.items():
        path = args.data_dir / f"{split}.jsonl"
        rows = inputs[split]
        if args.max_per_split > 0:
            rows = rows[: args.max_per_split]

        scored, _, dataset_sha256 = _evaluate_split(
            model=model,
            tokenizer=tokenizer,
            rows=rows,
            split=split,
            data_path=path,
            output_dir=args.output_dir,
            mode=args.mode,
            max_per_split=args.max_per_split,
            batch_size=args.batch_size,
            resume=args.resume,
            metadata=metadata,
            previous_meta=previous_meta,
            few_shot_prefix=few_shot_prefix,
            generate_single_fn=generate_greedy,
            generate_batch_fn=generate_greedy_batch,
            partial_meta_paths=partial_meta_paths,
        )
        summary[split] = aggregate_scores(scored)
        summary[split].update(
            partial=bool(args.max_per_split) or len(rows) != expected_n,
            dataset_sha256=dataset_sha256,
        )

    if args.include_counterfactual:
        _, cf_raw_preds, cf_sha = _evaluate_split(
            model=model,
            tokenizer=tokenizer,
            rows=cf_rows,
            split="test_counterfactual",
            data_path=cf_path,
            output_dir=args.output_dir,
            mode=args.mode,
            max_per_split=args.max_per_split,
            batch_size=args.batch_size,
            resume=args.resume,
            metadata=metadata,
            previous_meta=previous_meta,
            few_shot_prefix=few_shot_prefix,
            generate_single_fn=generate_greedy,
            generate_batch_fn=generate_greedy_batch,
            partial_meta_paths=partial_meta_paths,
        )
        cf_report = evaluate_counterfactual(cf_rows, cf_raw_preds)
        cf_report["dataset_sha256"] = cf_sha
        cf_report["partial"] = bool(args.max_per_split)
        cf_md = format_counterfactual_markdown(cf_report)
        print(f"\n=== Counterfactual Results ({args.mode}) ===\n{cf_md}\n")
        (args.output_dir / f"{args.mode}_counterfactual_summary.json").write_text(
            json.dumps(cf_report, indent=2), encoding="utf-8"
        )
        (args.output_dir / f"{args.mode}_counterfactual_summary.md").write_text(
            cf_md + "\n", encoding="utf-8"
        )

    metadata["partial"] = any(m["partial"] for m in summary.values())
    md = format_markdown_table(summary)
    if metadata["partial"]:
        md = "**Partial run. Exclude from final comparisons.**\n\n" + md
    print(f"\n=== Benchmark Results ({args.mode}) ===\n{md}\n")
    (args.output_dir / f"{args.mode}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (args.output_dir / f"{args.mode}_summary.md").write_text(
        md + "\n", encoding="utf-8"
    )
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for partial_meta_path in partial_meta_paths:
        partial_meta_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
