"""Preview an AutoScientist LoRA job, explicitly launch one, or resume a download."""

import argparse
import hashlib
import json
import os
import re
import tarfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
MAX_ZSTD_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
VALID_LORA_RANKS = (1, 2, 4, 8, 16, 32, 64)


@contextmanager
def _open_checkpoint_tar(path: Path):
    with path.open("rb") as fh:
        magic = fh.read(4)
    if magic == ZSTD_MAGIC:
        import zstandard as zstd

        with TemporaryDirectory() as tmp_dir:
            tar_path = Path(tmp_dir) / "checkpoint.tar"
            total = 0
            with (
                path.open("rb") as src,
                tar_path.open("wb") as dst,
                zstd.ZstdDecompressor().stream_reader(src) as reader,
            ):
                while True:
                    chunk = reader.read(1048576)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_ZSTD_UNCOMPRESSED_BYTES:
                        raise ValueError(
                            "Decompressed Zstd checkpoint exceeds safety cap"
                        )
                    dst.write(chunk)
            with tarfile.open(tar_path, "r:") as archive:
                yield archive
        return
    with tarfile.open(path, "r:*") as archive:
        yield archive


def _serialize_hyperparams(hyperparams) -> dict | None:
    if hyperparams is None:
        return None
    if hasattr(hyperparams, "model_dump"):
        dumped = hyperparams.model_dump(exclude_none=True)
        return dumped if isinstance(dumped, dict) else None
    return hyperparams if isinstance(hyperparams, dict) else None


def build_autoscientist_payload(
    dataset_id,
    model="Qwen/Qwen3.5-4B",
    lora_r=16,
    lora_alpha=32,
    max_iterations=1,
    augmentation_domain_rows=0,
    augmentation_general_rows=0,
    target_win_rate=None,
    auto_hyperparams=False,
    data_format="instruction",
):
    if not 1 <= max_iterations <= 5:
        raise ValueError("max_iterations must be between 1 and 5.")
    if augmentation_domain_rows < 0 or augmentation_general_rows < 0:
        raise ValueError("Augmentation row counts must be non-negative.")
    if target_win_rate is not None and not (0.5 <= target_win_rate <= 1.0):
        raise ValueError("target_win_rate must be in [0.5, 1.0].")
    # Mapping was established at ingestion. Adapted column names may differ.
    payload = {
        "dataset_id": dataset_id,
        "model": model,
        "training_method": "instruction",
        "augmentation_domain_rows": augmentation_domain_rows,
        "augmentation_general_rows": augmentation_general_rows,
        "max_iterations": max_iterations,
    }
    if data_format:
        payload["data_format"] = data_format
    if target_win_rate is not None:
        payload["target_win_rate"] = target_win_rate
    if not auto_hyperparams:
        if lora_r not in VALID_LORA_RANKS or lora_alpha not in (lora_r, 2 * lora_r):
            raise ValueError(
                "Rank must be a power of 2 in 1..64 and alpha must equal rank or twice rank."
            )
        payload["hyperparams"] = {
            "training_type": "lora",
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
        }
    payload["idempotency_key"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()
    return payload


def launch(client, payload):
    models = client.autoscientist.list_models().models

    def _supports_lora_sft(model_obj) -> bool:
        if getattr(model_obj, "id", None) != payload["model"]:
            return False
        training_types = getattr(model_obj, "training_types", ())
        if not isinstance(training_types, (list, tuple, set)) or "lora" not in [
            str(t).lower() for t in training_types
        ]:
            return False
        methods = getattr(model_obj, "methods", None)
        return not (
            isinstance(methods, (list, tuple, set))
            and methods
            and "sft" not in [str(m).lower() for m in methods]
        )

    if not any(_supports_lora_sft(m) for m in models):
        raise ValueError("Requested LoRA model is not available")
    dataset = client.datasets.get_status(payload["dataset_id"])
    if dataset.status != "succeeded":
        raise RuntimeError(
            f"Dataset is {dataset.status}. Complete processing before training."
        )
    effective_rows = (
        (dataset.row_count or 0)
        + int(payload.get("augmentation_domain_rows", 0))
        + int(payload.get("augmentation_general_rows", 0))
    )
    if effective_rows < 1000:
        raise ValueError("Confirm at least 1,000 effective training rows before launch")
    return client.autoscientist.create(**payload)


def launch_once(client, payload, metadata, repeat=False):
    # SDK idempotency only applies while a job is still active.
    receipt = metadata / f"run-{payload['idempotency_key']}.json"
    if receipt.exists() and not repeat:
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        raise ValueError(
            f"Already launched. Use --resume {previous['run_id']} or "
            "--launch --repeat for another billable run."
        )
    run_id = launch(client, payload).id
    print(f"Run started. If interrupted use --resume {run_id}", flush=True)
    record = json.dumps(dict(run_id=run_id, **payload), indent=2)
    receipt.write_text(record, encoding="utf-8")
    (metadata / "autoscientist_run.json").write_text(record, encoding="utf-8")
    return run_id


def checkpoint_hashes(path):
    files = {
        "adapter_config.json": "config_sha256",
        "adapter_model.safetensors": "adapter_sha256",
    }
    result = {}
    roots = set()
    with _open_checkpoint_tar(path) as archive:
        for entry in archive:
            member = PurePosixPath(entry.name)
            key = files.get(member.name)
            if not key:
                continue
            roots.add(member.parent)
            if (
                len(roots) != 1
                or member.is_absolute()
                or ".." in member.parts
                or "\\" in entry.name
            ):
                raise ValueError("Inconsistent or unsafe checkpoint paths")
            if key in result or not entry.isfile() or not 0 < entry.size <= 2**31:
                raise ValueError("Invalid or ambiguous adapter files")
            digest = hashlib.sha256()
            with archive.extractfile(entry) as stream:
                for chunk in iter(lambda: stream.read(1048576), b""):
                    digest.update(chunk)
            result[key] = digest.hexdigest()
    if len(result) != 2:
        raise ValueError("Missing adapter configuration or weights")
    return result


def download(client, run_id, dest):
    # https://docs.adaptionlabs.ai/runbooks/train-with-autoscientist/
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
        raise ValueError("Unexpected run ID")
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / f"policyguard_{run_id}.tgz"
    with TemporaryDirectory(dir=dest) as folder:
        tmp = Path(folder) / "download.tgz"
        with client.autoscientist.with_streaming_response.download(run_id) as response:
            response.stream_to_file(str(tmp))
        hashes = checkpoint_hashes(tmp)
        digest = hashlib.sha256()
        with tmp.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        tmp.replace(archive)
    print("Downloaded", archive)
    return digest.hexdigest(), hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dataset-id")
    mode.add_argument("--resume", metavar="RUN_ID")
    mode.add_argument("--list-models-only", action="store_true")
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Start a billable run up to --max-iterations after checking price",
    )
    parser.add_argument(
        "--repeat",
        action="store_true",
        help="Allow a repeated billable launch of the same configuration",
    )
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-iterations", type=int, default=1)
    parser.add_argument("--augmentation-domain-rows", type=int, default=0)
    parser.add_argument("--augmentation-general-rows", type=int, default=0)
    parser.add_argument("--target-win-rate", type=float, default=None)
    parser.add_argument(
        "--auto-hyperparams",
        action="store_true",
        help="Let AutoScientist derive optimal LoRA rank/lr/epochs from dataset size",
    )
    parser.add_argument(
        "--recommend-only",
        action="store_true",
        help="Query AutoScientist recommend_hyperparams without launching a billable job",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    if args.repeat and not args.launch:
        parser.error("--repeat requires --launch")
    if args.launch and args.recommend_only:
        parser.error("Choose either --launch or --recommend-only")
    if args.launch and not args.dataset_id:
        parser.error("--launch requires --dataset-id")
    if args.recommend_only and not args.dataset_id:
        parser.error("--recommend-only requires --dataset-id")
    if args.dataset_id:
        payload = build_autoscientist_payload(
            args.dataset_id,
            args.model,
            args.lora_r,
            args.lora_alpha,
            max_iterations=args.max_iterations,
            augmentation_domain_rows=args.augmentation_domain_rows,
            augmentation_general_rows=args.augmentation_general_rows,
            target_win_rate=args.target_win_rate,
            auto_hyperparams=args.auto_hyperparams,
        )
        print(json.dumps(payload, indent=2))
        if not args.launch and not args.recommend_only:
            print(
                "Preview only. Check the price on Adaption before --launch. One iteration is not a credit cap."
            )
            return
    if not os.environ.get("ADAPTION_API_KEY"):
        parser.error("Set ADAPTION_API_KEY for remote operations")
    from adaption import Adaption

    client = Adaption()
    if args.recommend_only:
        rec = client.autoscientist.recommend_hyperparams(
            dataset_id=args.dataset_id,
            model=args.model,
            augmentation_domain_rows=args.augmentation_domain_rows,
            augmentation_general_rows=args.augmentation_general_rows,
        )
        print(
            json.dumps(
                rec.model_dump(exclude_none=True)
                if hasattr(rec, "model_dump")
                else str(rec),
                indent=2,
            )
        )
        return
    if args.list_models_only:
        for model in client.autoscientist.list_models().models:
            print(model.id, model.training_types)
        return
    metadata = Path("outputs")
    metadata.mkdir(parents=True, exist_ok=True)
    run_id = args.resume
    if args.launch:
        run_id = launch_once(client, payload, metadata, args.repeat)
    if not run_id or not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
        parser.error("Invalid run ID")
    completed = client.autoscientist.wait_for_completion(run_id)
    if completed.status != "succeeded" or completed.id != run_id:
        err = getattr(completed, "error", None)
        detail = f": {err}" if isinstance(err, str) and err else ""
        raise RuntimeError(
            f"Check run {run_id} in Adaption. Status: {completed.status}{detail}"
        )
    if not completed.download_available:
        raise RuntimeError(f"Weights unavailable. Retry --resume {run_id} when ready.")
    sha, hashes = download(client, run_id, args.output_dir)
    summary = {
        "run_id": run_id,
        "status": completed.status,
        "model": completed.model,
        "dataset_id": completed.dataset_id,
        "training_method": getattr(completed, "training_method", None),
        "max_iterations": getattr(completed, "max_iterations", None),
        "target_win_rate": getattr(completed, "target_win_rate", None),
        "iterations_completed": completed.iterations_completed,
        "best_win_rate": completed.best_win_rate,
        "created_at": getattr(completed, "created_at", None),
        "completed_at": getattr(completed, "completed_at", None),
        "archive_sha256": sha,
        **hashes,
    }
    best_hyperparams = _serialize_hyperparams(
        getattr(completed, "best_hyperparams", None)
    )
    if best_hyperparams is not None:
        summary["best_hyperparams"] = best_hyperparams
    (metadata / "autoscientist_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
