"""Unpack a single LoRA checkpoint without trusting archive paths."""

import argparse
import json
import shutil
import tarfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
MAX_ZSTD_UNCOMPRESSED_BYTES = 512 * 1024 * 1024


@contextmanager
def _open_archive(source: Path):
    with source.open("rb") as fh:
        magic = fh.read(4)
    if magic == ZSTD_MAGIC:
        import zstandard as zstd

        with TemporaryDirectory() as tmp_dir:
            tar_path = Path(tmp_dir) / "checkpoint.tar"
            total = 0
            with (
                source.open("rb") as src,
                tar_path.open("wb") as dst,
                zstd.ZstdDecompressor().stream_reader(src) as reader,
            ):
                while True:
                    chunk = reader.read(1048576)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_ZSTD_UNCOMPRESSED_BYTES:
                        raise ValueError("Decompressed Zstd archive exceeds safety cap")
                    dst.write(chunk)
            with tarfile.open(tar_path, "r:") as archive:
                yield archive
        return
    with tarfile.open(source, "r:*") as archive:
        yield archive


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
        _open_archive(source) as archive,
        TemporaryDirectory(dir=target.parent) as tmp,
    ):
        stage = Path(tmp) / "adapter"
        stage.mkdir()
        evidence_stage = Path(tmp) / "evidence"
        evidence_stage.mkdir()
        roots = set()
        total_extracted = 0
        for member in archive:
            path = PurePosixPath(member.name)
            if (
                not member.isfile()
                or path.is_absolute()
                or ".." in path.parts
                or "\\" in member.name
                or not 0 < member.size <= MAX_ZSTD_UNCOMPRESSED_BYTES
            ):
                if path.name in ALLOWED or path.name in EVIDENCE_FILES:
                    raise ValueError("Invalid adapter archive entry")
                continue
            if path.name in ALLOWED:
                total_extracted += member.size
                if total_extracted > MAX_ZSTD_UNCOMPRESSED_BYTES:
                    raise ValueError("Extracted archive payload exceeds safety cap")
                roots.add(path.parent)
                if len(roots) != 1:
                    raise ValueError(
                        "Expected a single LoRA checkpoint directory with config and safetensors"
                    )
                with archive.extractfile(member) as extracted:
                    if extracted is None:
                        raise ValueError("Unreadable adapter archive entry")
                    with (stage / path.name).open("xb") as out:
                        shutil.copyfileobj(extracted, out)
            elif evidence_dir is not None and path.name in EVIDENCE_FILES:
                total_extracted += member.size
                if total_extracted > MAX_ZSTD_UNCOMPRESSED_BYTES:
                    raise ValueError("Extracted archive payload exceeds safety cap")
                dest_ev = evidence_stage / path.name
                if not dest_ev.exists():
                    with archive.extractfile(member) as extracted:
                        if extracted is None:
                            raise ValueError("Unreadable evidence archive entry")
                        with dest_ev.open("xb") as out:
                            shutil.copyfileobj(extracted, out)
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
            if evidence_dir.is_symlink():
                raise ValueError("Refusing symlink evidence directory")
            evidence_dir.mkdir(parents=True, exist_ok=True)
            resolved_ev = evidence_dir.resolve()
            for item in evidence_stage.iterdir():
                dest_item = evidence_dir / item.name
                if dest_item.is_symlink() or dest_item.resolve().parent != resolved_ev:
                    raise ValueError(f"Unsafe evidence destination: {dest_item}")
                shutil.copyfile(item, dest_item)
            provenance = {
                "raw_base_model_name_or_path": raw_base,
                "canonical_base_model_name_or_path": canonical_base,
                "r": config.get("r"),
                "lora_alpha": config.get("lora_alpha"),
            }
            prov_path = evidence_dir / "adapter_provenance.json"
            if prov_path.is_symlink() or prov_path.resolve().parent != resolved_ev:
                raise ValueError(f"Unsafe provenance destination: {prov_path}")
            prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf8")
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
