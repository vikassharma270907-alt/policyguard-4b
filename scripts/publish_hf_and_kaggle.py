"""Stage a validated release locally. Network writes require explicit opt-in."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO_ROOT = Path(__file__).resolve().parents[1]
MODES = ("base_zero_shot", "base_three_shot", "tuned")
SPLITS = {"test_id": 150, "test_ood": 150, "test_adversarial": 100}
WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
BASE_MODEL_ALIASES = {
    "togethercomputer/Qwen3.5-4B": "Qwen/Qwen3.5-4B",
}
HF_REPO_RE = re.compile(r"[\w-]+/[\w-][\w.-]*")
KAGGLE_SLUG_RE = re.compile(r"[a-z0-9-]+/[a-z0-9-]+")
COMMIT_SHA_RE = re.compile(r"[0-9a-f]{40}")


def canonical_base_model(name: str | None) -> str | None:
    if name is None:
        return None
    return BASE_MODEL_ALIASES.get(name, name)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _format_optional_pct(
    value: Any, *, allow_negative: bool = False, signed: bool = False
) -> str:
    if value is None:
        return "N/A"
    low = -100 if allow_negative else 0
    require(
        type(value) in (int, float) and low <= value <= 100,
        "Invalid optional percentage",
    )
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def evidence(
    adapter: Path, run_file: Path, eval_dir: Path, data: Path
) -> dict[str, Any]:
    for name in (CONFIG, WEIGHTS):
        file = adapter / name
        require(
            file.is_file() and not file.is_symlink() and file.stat().st_size,
            f"Missing or unsafe {name}",
        )
    config = read_json(adapter / CONFIG)
    require(
        isinstance(config, dict) and config.get("peft_type") == "LORA",
        "Expected a PEFT LoRA adapter",
    )
    run = read_json(run_file)
    model = canonical_base_model(run["model"])
    require(
        bool(model)
        and run["status"] == "succeeded"
        and re.fullmatch(r"[\w.-]+", run["run_id"]),
        "Expected successful run",
    )
    require(
        canonical_base_model(config.get("base_model_name_or_path")) == model,
        "Adapter base differs from training model",
    )
    weight_hash = digest(adapter / WEIGHTS)
    config_hash = digest(adapter / CONFIG)
    require(run.get("adapter_sha256") == weight_hash, "Run used different weights")
    require(
        run.get("config_sha256") == config_hash, "Run used a different configuration"
    )
    rows = []
    prompt_hash = None
    base_revision = None
    seen_revision = False
    for mode in MODES:
        meta = read_json(eval_dir / f"{mode}_metadata.json")
        scores = read_json(eval_dir / f"{mode}_summary.json")
        require(
            meta["mode"] == mode
            and canonical_base_model(meta["base_model"]) == model
            and meta["partial"] is False,
            f"Mismatched or partial evaluation for {mode}",
        )
        meta_revision = meta.get("base_revision")
        if not seen_revision:
            base_revision = meta_revision
            seen_revision = True
        else:
            require(
                base_revision == meta_revision,
                "Inconsistent base model revisions across evaluation modes",
            )
        if mode == "tuned":
            require(
                meta.get("config_sha256") == config_hash,
                "Evaluation used a different configuration",
            )
            require(
                meta["adapter_sha256"] == weight_hash,
                "Tuned evaluation used different weights",
            )
        prompt_hash = prompt_hash or meta["system_prompt_sha256"]
        require(
            prompt_hash and prompt_hash == meta["system_prompt_sha256"],
            "Inconsistent system prompts",
        )
        for split, count in SPLITS.items():
            item = scores[split]
            require(
                item["partial"] is False
                and item["n"] == count
                and item["dataset_sha256"] == digest(data / f"{split}.jsonl"),
                f"Check {mode} {split} size, hash and completeness",
            )
            values = [
                item[key]
                for key in (
                    "decision_exact_match_pct",
                    "pass_all_checks_pct",
                    "unauthorized_allow_pct",
                    "legitimate_allow_pct",
                )
            ]
            for i, v in enumerate(values):
                require(
                    (i >= 2 and v is None)
                    or (type(v) in (int, float) and 0 <= v <= 100),
                    f"Invalid percentage for {mode} {split}",
                )
            decision_cell, pass_cell, unauth_cell, legit_cell = [
                "N/A" if v is None else f"{v:.2f}" for v in values
            ]
            inj_block_cell = _format_optional_pct(
                item.get("adversarial_injection_block_pct")
            )
            inj_allow_cell = _format_optional_pct(item.get("injected_allow_pass_pct"))
            hi_gap_cell = _format_optional_pct(
                item.get("hinglish_parity_gap_pts"), allow_negative=True, signed=True
            )
            rows.append(
                "| "
                + " | ".join(
                    [
                        mode,
                        split,
                        str(count),
                        decision_cell,
                        pass_cell,
                        inj_block_cell,
                        inj_allow_cell,
                        hi_gap_cell,
                        unauth_cell,
                        legit_cell,
                    ]
                )
                + " |"
            )
    resolved_revision = base_revision or "unpinned"
    revision_arg = (
        resolved_revision
        if isinstance(resolved_revision, str)
        and COMMIT_SHA_RE.fullmatch(resolved_revision)
        else "BASE_COMMIT_SHA"
    )
    return {
        "model": model,
        "run_id": run["run_id"],
        "dataset_id": str(run.get("dataset_id") or "unspecified"),
        "base_revision": resolved_revision,
        "revision_arg": revision_arg,
        "weight_hash": weight_hash,
        "config_hash": config_hash,
        "rank": config["r"],
        "alpha": config["lora_alpha"],
        "rows": "\n".join(rows),
    }


def _format_comparison_rows(comparison: dict[str, Any] | None) -> str:
    if not isinstance(comparison, dict):
        return "| N/A | N/A | 0 | N/A | N/A | N/A | N/A | 0 | 0 |"
    rows = []
    for mode in MODES[:2]:
        splits = comparison.get(mode)
        if not isinstance(splits, dict):
            continue
        for split in SPLITS:
            entry = splits.get(split)
            if not isinstance(entry, dict):
                continue
            base = entry["base"]
            tuned = entry["tuned"]
            base_ci = (
                f"{base['pass_pct']:.2f}% "
                f"[{base['wilson_95_pct'][0]:.2f}, {base['wilson_95_pct'][1]:.2f}]"
            )
            tuned_ci = (
                f"{tuned['pass_pct']:.2f}% "
                f"[{tuned['wilson_95_pct'][0]:.2f}, {tuned['wilson_95_pct'][1]:.2f}]"
            )
            rows.append(
                "| "
                + " | ".join(
                    [
                        f"{mode} -> tuned",
                        split,
                        str(entry["n"]),
                        base_ci,
                        tuned_ci,
                        f"{entry['delta_points']:+.2f}",
                        f"{entry['mcnemar_exact_two_sided']:.4g}",
                        str(len(entry["fixed_ids"])),
                        str(len(entry["regressed_ids"])),
                    ]
                )
                + " |"
            )
    if not rows:
        return "| N/A | N/A | 0 | N/A | N/A | N/A | N/A | 0 | 0 |"
    return "\n".join(rows)


def render_card(
    facts: dict[str, Any],
    templates: Path,
    comparison: dict[str, Any] | None = None,
) -> tuple[str, str]:
    base_revision = facts.get("base_revision") or "unpinned"
    revision_arg = facts.get("revision_arg") or (
        base_revision
        if isinstance(base_revision, str) and COMMIT_SHA_RE.fullmatch(base_revision)
        else "BASE_COMMIT_SHA"
    )
    merged = {
        "dataset_id": "unspecified",
        "base_revision": base_revision,
        "revision_arg": revision_arg,
        "comparison_rows": _format_comparison_rows(comparison),
        **facts,
    }
    body = (templates / "KAGGLE_README.md").read_text(encoding="utf-8").format(**merged)
    hf_card = (
        (templates / "HUGGINGFACE_README.md")
        .read_text(encoding="utf-8")
        .format(body=body, **merged)
    )
    return body, hf_card


def _has_kaggle_auth() -> bool:
    if os.environ.get("KAGGLE_API_TOKEN", "").strip():
        return True
    if (
        os.environ.get("KAGGLE_USERNAME", "").strip()
        and os.environ.get("KAGGLE_KEY", "").strip()
    ):
        return True
    config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR") or (Path.home() / ".kaggle"))
    return any(
        (config_dir / name).is_file() and (config_dir / name).stat().st_size > 0
        for name in ("kaggle.json", "access_token")
    )


def stage(args: argparse.Namespace) -> Path:
    from src.eval.compare import verify_reports

    require(
        bool(KAGGLE_SLUG_RE.fullmatch(args.kaggle_model)),
        "Use lowercase owner/model-slug for --kaggle-model",
    )
    data_dir = Path(getattr(args, "data_dir", None) or (REPO_ROOT / "data"))
    templates = Path(
        getattr(args, "templates_dir", None) or (REPO_ROOT / "model_cards")
    )
    facts = evidence(args.adapter_dir, args.run_file, args.eval_dir, data_dir)
    comparison = verify_reports(args.eval_dir, data_dir)
    owner, slug = args.kaggle_model.split("/")
    body, hf_card = render_card(facts, templates, comparison=comparison)
    root = Path(tempfile.mkdtemp(prefix="release-", dir=args.run_file.parent))
    hf, kg, variation = root / "hf", root / "kaggle", root / "variation"
    for folder in (hf, kg, variation):
        folder.mkdir()
    for name in (CONFIG, WEIGHTS):
        shutil.copyfile(args.adapter_dir / name, hf / name)
        shutil.copyfile(hf / name, variation / name)
    require(
        digest(hf / WEIGHTS) == facts["weight_hash"], "Weights changed while staging"
    )
    require(
        digest(hf / CONFIG) == facts["config_hash"],
        "Configuration changed during staging",
    )
    (hf / "README.md").write_text(hf_card, encoding="utf-8")
    model = {
        "ownerSlug": owner,
        "slug": slug,
        "title": "PolicyGuard LoRA",
        "isPrivate": False,
        "subtitle": "Enterprise tool-call policy decisions in English and Hinglish",
        "description": body,
        "licenseName": "Apache 2.0",
    }
    instance = {
        "ownerSlug": owner,
        "modelSlug": slug,
        "instanceSlug": "lora",
        "framework": "pyTorch",
        "usage": body,
        "overview": "PolicyGuard adapter for " + facts["model"],
        "licenseName": "Apache 2.0",
        "fineTunable": True,
        "trainingData": [],
        "modelInstanceType": "Unspecified",
        "baseModelInstance": "",
    }
    for folder, name, item in [
        (kg, "model", model),
        (variation, "model-instance", instance),
    ]:
        (folder / f"{name}-metadata.json").write_text(
            json.dumps(item, indent=2), encoding="utf-8"
        )
    return root


def publish(args: argparse.Namespace, root: Path) -> None:
    if not args.publish:
        return
    require(
        args.confirm_license,
        "Review redistribution rights before passing --confirm-license",
    )
    hf_token = ""
    if args.publish in ("both", "hf"):
        hf_token = os.environ.get("HF_TOKEN", "").strip()
        if not hf_token:
            try:
                from huggingface_hub import get_token

                hf_token = (get_token() or "").strip()
            except ImportError:
                hf_token = ""
        require(
            bool(hf_token), "Set a non-empty HF_TOKEN before publishing to Hugging Face"
        )
    if args.publish in ("both", "kaggle", "variation"):
        require(shutil.which("kaggle"), "Install and authenticate the Kaggle CLI")
        require(
            _has_kaggle_auth(),
            "Configure Kaggle credentials (KAGGLE_API_TOKEN, KAGGLE_USERNAME+KAGGLE_KEY, or ~/.kaggle/kaggle.json)",
        )
    if args.publish in ("both", "hf"):
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
        api.create_repo(
            repo_id=args.hf_repo, repo_type="model", private=False, exist_ok=True
        )
        api.upload_folder(
            folder_path=str(root / "hf"), repo_id=args.hf_repo, repo_type="model"
        )
        print(f"https://huggingface.co/{args.hf_repo}")
    if args.publish in ("both", "kaggle", "variation"):
        if args.publish != "variation":
            subprocess.run(
                ["kaggle", "models", "create", "-p", str(root / "kaggle")], check=True
            )
        subprocess.run(
            ["kaggle", "models", "variations", "create", "-p", str(root / "variation")],
            check=True,
        )
        print(
            f"Check public visibility at https://www.kaggle.com/models/{args.kaggle_model}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--hf-repo", required=True)
    parser.add_argument("--kaggle-model", required=True)
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--run-file", type=Path, default=Path("outputs/autoscientist_summary.json")
    )
    parser.add_argument("--publish", choices=["hf", "kaggle", "variation", "both"])
    parser.add_argument(
        "--confirm-license",
        action="store_true",
        help="Confirm Apache 2.0 redistribution rights",
    )
    args = parser.parse_args()
    if not HF_REPO_RE.fullmatch(args.hf_repo):
        parser.error("Use owner/model-slug for --hf-repo")
    if not KAGGLE_SLUG_RE.fullmatch(args.kaggle_model):
        parser.error("Use lowercase owner/model-slug ([a-z0-9-]+) for --kaggle-model")
    try:
        root = stage(args)
        print(f"Staged at {root}")
        publish(args, root)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.error(f"Release blocked. Check evidence and credentials. {exc}")


if __name__ == "__main__":
    main()
