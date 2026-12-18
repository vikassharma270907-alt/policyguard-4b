"""Unpack a single LoRA checkpoint without trusting archive paths."""

import argparse
import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

REQUIRED = {"adapter_config.json", "adapter_model.safetensors"}
ALLOWED = REQUIRED | {
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "merges.txt",
    "vocab.json",
    "chat_template.jinja",
    "added_tokens.json",
}
EVIDENCE_FILES = {
    "trainer_state.json",
    "training-metrics.png",
    "win-rates.png",
    "README.md",
}
BASE_MODEL_ALIASES = {
    "togethercomputer/Qwen3.5-4B": "Qwen/Qwen3.5-4B",
}


def unpack(source: Path, target: Path, evidence_dir: Path | None = None):
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with (
        tarfile.open(source, "r:*") as archive,
        TemporaryDirectory(dir=target.parent) as tmp,
    ):
        stage = Path(tmp) / "adapter"
        stage.mkdir()
        evidence_stage = Path(tmp) / "evidence"
        evidence_stage.mkdir()
        roots = set()
        for member in archive:
            path = PurePosixPath(member.name)
            if (
                not member.isfile()
                or path.is_absolute()
                or ".." in path.parts
                or "\\" in member.name
                or not 0 < member.size <= 2**31
            ):
                if path.name in ALLOWED or path.name in EVIDENCE_FILES:
                    raise ValueError("Invalid adapter archive entry")
                continue
            if path.name in ALLOWED:
                roots.add(path.parent)
                if len(roots) != 1:
                    raise ValueError(
                        "Expected a single LoRA checkpoint directory with config and safetensors"
                    )
                with (stage / path.name).open("xb") as out:
                    shutil.copyfileobj(archive.extractfile(member), out)
            elif evidence_dir is not None and path.name in EVIDENCE_FILES:
                dest_ev = evidence_stage / path.name
                if not dest_ev.exists():
                    with dest_ev.open("xb") as out:
                        shutil.copyfileobj(archive.extractfile(member), out)
        if len(roots) != 1 or not REQUIRED.issubset(p.name for p in stage.iterdir()):
            raise ValueError(
                "Expected a single LoRA checkpoint with config and safetensors"
            )
        config_path = stage / "adapter_config.json"
        config = json.loads(config_path.read_text(encoding="utf8"))
        if not isinstance(config, dict) or config.get("peft_type") != "LORA":
            raise ValueError("Expected a LoRA adapter")
        raw_base = config.get("base_model_name_or_path")
        canonical_base = BASE_MODEL_ALIASES.get(raw_base, raw_base)
        if evidence_dir is not None:
            evidence_dir.mkdir(parents=True, exist_ok=True)
            for item in evidence_stage.iterdir():
                shutil.copyfile(item, evidence_dir / item.name)
            provenance = {
                "raw_base_model_name_or_path": raw_base,
                "canonical_base_model_name_or_path": canonical_base,
                "r": config.get("r"),
                "lora_alpha": config.get("lora_alpha"),
            }
            (evidence_dir / "adapter_provenance.json").write_text(
                json.dumps(provenance, indent=2), encoding="utf8"
            )
        stage.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--target", type=Path, default=Path("checkpoints/best_adapter"))
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=Path("outputs/autoscientist_evidence"),
    )
    args = parser.parse_args()
    unpack(args.archive, args.target, evidence_dir=args.evidence_dir)
    print(args.target)
