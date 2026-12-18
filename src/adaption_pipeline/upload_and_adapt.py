"""Preflight the generated training split and optionally upload only prompt/completion."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

MAPPING = {"prompt": "prompt", "completion": "completion"}
BLUEPRINT_PROMPT = (
    "Preserve the exact PolicyGuard CHECKS bullet format and strict ```json ... ``` "
    "PolicyDecision v1 schema (decision, tool_call, cited_policy_ids in POL-00 format, "
    "injection_detected, risk_level, explanation). Never alter ground-truth decisions, "
    "tool names, numeric arguments, or POL-0x policy IDs."
)


def build_adapt_request(dataset_id: str, estimate: bool = True) -> dict:
    return {
        "dataset_id": dataset_id,
        "column_mapping": dict(MAPPING),
        "recipe_specification": {
            "recipes": {
                "prompt_rephrase": False,
                "deduplication": False,
                "reasoning_traces": False,
            }
        },
        "brand_controls": {
            "length": "concise",
            "blueprint": BLUEPRINT_PROMPT,
        },
        "training_type": "instruction_dataset",
        "estimate": estimate,
    }


def validate_adapted_rows(rows: list[dict]) -> dict[str, int]:
    from src.eval.scorer import _valid_trace_format
    from src.oracle import parse_model_output

    total = len(rows)
    if total == 0:
        raise ValueError("Adapted dataset download is empty (0 rows)")
    valid = 0
    invalid_ids: list[int] = []
    for idx, row in enumerate(rows, 1):
        # Prefer enhanced_completion/completion; never mask corrupted rewrites with original_completion.
        comp = (
            row["enhanced_completion"]
            if "enhanced_completion" in row
            else row.get("completion", "")
        )
        ok, decision, _ = parse_model_output(comp)
        if (
            isinstance(comp, str)
            and ok
            and decision is not None
            and decision.has_consistent_injection_flag()
            and _valid_trace_format(comp)
        ):
            valid += 1
        else:
            invalid_ids.append(idx)
    return {
        "total_rows": total,
        "valid_schema_rows": valid,
        "invalid_schema_rows": len(invalid_ids),
        "sample_invalid_indices": invalid_ids[:10],
    }


def stage_training(source: Path, staged: Path) -> int:
    if source.name != "train_adaption_upload.jsonl":
        raise ValueError("Only the generated train_adaption_upload.jsonl is accepted")
    manifest = json.loads(
        source.with_name("dataset_manifest.json").read_text(encoding="utf-8")
    )
    spec = manifest["adaption_upload_file"]
    content = source.read_bytes()
    if (
        spec["contains_test_data"] is not False
        or spec["file"] != source.name
        or hashlib.sha256(content).hexdigest() != spec["sha256"]
    ):
        raise ValueError("Training file does not match manifest. Rebuild the splits.")
    core_spec = manifest["splits"]["train_core"]
    core = source.with_name("train_core.jsonl").read_bytes()
    if (
        hashlib.sha256(core).hexdigest() != core_spec["sha256"]
        or core_spec["rows"] != spec["rows"]
    ):
        raise ValueError("Training split does not match manifest")
    originals = iter(line for line in core.decode("utf-8").split("\n") if line.strip())
    prompts = set()
    with staged.open("x", encoding="utf-8", newline="\n") as out:
        for i, line in enumerate(content.decode("utf-8").split("\n"), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not all(isinstance(row.get(k), str) and row[k].strip() for k in MAPPING):
                raise ValueError(f"Invalid training pair on line {i}")
            original = json.loads(next(originals, "{}"))
            if original.get("split") != "train_core" or any(
                original.get(k) != row[k] for k in MAPPING
            ):
                raise ValueError(f"Upload pair differs from training split on line {i}")
            if row["prompt"] in prompts:
                raise ValueError(f"Duplicate training prompt on line {i}")
            prompts.add(row["prompt"])
            out.write(
                json.dumps({k: row[k] for k in MAPPING}, ensure_ascii=False) + "\n"
            )
    if not prompts or len(prompts) != spec["rows"] or next(originals, None) is not None:
        raise ValueError("Unexpected training count")
    return len(prompts)


def _upload_dataset(
    client, staged: Path, raw: bool, wait: bool = True
) -> tuple[str, str | None]:
    # https://docs.adaptionlabs.ai/autoscientist/run-on-non-adapted-data/
    options = {"processing_mode": "raw", "column_mapping": MAPPING} if raw else {}
    result = client.datasets.upload_file(str(staged), **options)
    dataset_id = result.dataset_id
    status = getattr(result, "status", None)
    if wait:
        completed = client.datasets.wait_for_completion(dataset_id)
        status = getattr(completed, "status", status)
        if status == "failed":
            err = getattr(getattr(completed, "error_data", None), "message", None)
            detail = f": {err}" if isinstance(err, str) and err else ""
            raise RuntimeError(f"Dataset ingestion failed for {dataset_id}{detail}")
    return dataset_id, status if isinstance(status, str) else None


def upload(client, staged: Path, raw: bool, wait: bool = True):
    dataset_id, _ = _upload_dataset(client, staged, raw, wait=wait)
    return dataset_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file", type=Path, default=Path("data/train_adaption_upload.jsonl")
    )
    parser.add_argument(
        "--upload", action="store_true", help="Actually upload after local validation"
    )
    parser.add_argument(
        "--raw", action="store_true", help="Skip Adaptive Data adaptation"
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Return immediately after upload without waiting for dataset completion",
    )
    parser.add_argument(
        "--dataset-id",
        help="Existing Adaption dataset ID for --estimate-only, --adapt, or --validate-adapted",
    )
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Quote Adaptive Data credit cost via datasets.adapt(estimate=True) without launching",
    )
    parser.add_argument(
        "--adapt",
        action="store_true",
        help="Run Adaptive Data Blueprint adaptation on the uploaded dataset",
    )
    parser.add_argument(
        "--validate-adapted",
        action="store_true",
        help="Download dataset rows and validate every completion against PolicyDecision v1",
    )
    args = parser.parse_args()
    if args.estimate_only and args.adapt:
        parser.error("Choose either --estimate-only or --adapt")
    if args.raw and (args.adapt or args.estimate_only):
        parser.error("--raw cannot be combined with --adapt or --estimate-only")

    dataset_id = args.dataset_id
    if not dataset_id or args.upload:
        with TemporaryDirectory() as folder:
            staged = Path(folder) / "policyguard-train.jsonl"
            count = stage_training(args.file, staged)
            print(
                f"Preflight passed for {count} training pairs. Columns: prompt, completion."
            )
            if (
                not args.upload
                and not args.estimate_only
                and not args.adapt
                and not args.validate_adapted
            ):
                print("Local check only. Use --upload to send the validated pairs.")
                return
            if args.upload:
                if not os.environ.get("ADAPTION_API_KEY"):
                    parser.error("Set ADAPTION_API_KEY before upload")
                from adaption import Adaption

                meta = {
                    "source_file": str(args.file),
                    "rows": count,
                    "raw": args.raw,
                    "upload_sha256": hashlib.sha256(staged.read_bytes()).hexdigest(),
                }
                dest = Path("outputs/adaption_dataset.json")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dataset_id, status = _upload_dataset(
                    Adaption(), staged, args.raw, wait=not args.no_wait
                )
                meta["dataset_id"] = dataset_id
                meta["status"] = status
                print("Uploaded dataset_id:", meta["dataset_id"])
                if status is not None:
                    print("Dataset status:", status)
                dest.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if args.estimate_only or args.adapt or args.validate_adapted:
        if not dataset_id:
            parser.error("Provide --dataset-id or combine with --upload")
        if not os.environ.get("ADAPTION_API_KEY"):
            parser.error("Set ADAPTION_API_KEY for remote operations")
        from adaption import Adaption

        client = Adaption()
        dest = Path("outputs/adaption_dataset.json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        existing = (
            json.loads(dest.read_text(encoding="utf-8")) if dest.is_file() else {}
        )
        target_dataset_id = dataset_id
        if args.estimate_only or args.adapt:
            req = build_adapt_request(dataset_id, estimate=args.estimate_only)
            resp = client.datasets.adapt(**req)
            info = (
                resp.model_dump(exclude_none=True)
                if hasattr(resp, "model_dump")
                else {"status": getattr(resp, "status", None)}
            )
            print(json.dumps(info, indent=2))
            resp_ds_id = getattr(resp, "dataset_id", None)
            if isinstance(resp_ds_id, str) and resp_ds_id:
                target_dataset_id = resp_ds_id
            existing.update(
                {
                    "dataset_id": target_dataset_id,
                    "source_dataset_id": dataset_id,
                    "adapt_response": info,
                }
            )
            if args.adapt and not args.no_wait:
                completed = client.datasets.wait_for_completion(target_dataset_id)
                status = getattr(completed, "status", None)
                existing["status"] = status
                existing["row_count"] = getattr(completed, "row_count", None)
                dest.write_text(json.dumps(existing, indent=2), encoding="utf-8")
                if status != "succeeded":
                    err_data = getattr(completed, "error_data", None)
                    err_msg = getattr(err_data, "message", None)
                    detail = f": {err_msg}" if err_msg else ""
                    raise RuntimeError(
                        f"Adaptive Data job {target_dataset_id} failed with status {status}{detail}"
                    )
                print(
                    "Adapted dataset ID:",
                    target_dataset_id,
                    "status:",
                    existing["status"],
                )
            dest.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        if args.validate_adapted:
            with TemporaryDirectory() as folder:
                dl_path = Path(folder) / "adapted.jsonl"
                with client.datasets.with_streaming_response.download(
                    target_dataset_id, file_format="jsonl"
                ) as r:
                    r.stream_to_file(str(dl_path))
                rows = [
                    json.loads(line)
                    for line in dl_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            report = validate_adapted_rows(rows)
            print(json.dumps(report, indent=2))
            existing["adapted_validation"] = report
            dest.write_text(json.dumps(existing, indent=2), encoding="utf-8")
            if report["invalid_schema_rows"] > 0:
                raise RuntimeError(
                    f"Adapted dataset has {report['invalid_schema_rows']} invalid completions"
                )
    if not args.raw:
        print(
            "In Adaptive Data map prompt to prompt and completion to completion. "
            "Review Blueprint settings and cost before adaptation. Preserve decision JSON and citations."
        )
    print("Inspect processed examples and class balance in Visualize before training.")


if __name__ == "__main__":
    main()
