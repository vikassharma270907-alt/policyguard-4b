import io
import json
import tarfile
from pathlib import Path

import nbformat
import pytest

from scripts.extract_adapter import unpack


def test_notebook():
    raw = Path("notebooks/kaggle_t4_reproducible_eval.ipynb").read_text(
        encoding="utf-8"
    )
    assert "Â·" not in raw
    nb = nbformat.read("notebooks/kaggle_t4_reproducible_eval.ipynb", as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            compile(cell.source, "<notebook>", "exec")
    sources = "\n".join(cell.source for cell in nb.cells if cell.cell_type == "code")
    assert "USE_CAUSAL_LM_FALLBACK = False" in sources
    assert "--use-causal-lm-fallback" in sources
    assert 'REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"' in sources
    assert ".[inference,dev]" not in sources
    assert "--ignore=tests/test_package.py" in sources
    assert '"--no-deps", "-e", "."' in sources
    pyproject = Path("pyproject.toml").read_text(encoding="utf-8")
    assert 'requires-python = ">=3.11"' in pyproject


@pytest.mark.parametrize("folder", ["run/", "../"])
def test_archive(tmp_path, folder):
    src = tmp_path / "run.tgz"
    dest = tmp_path / "best"
    with tarfile.open(src, "w:gz") as tar:
        for name, data in [
            ("adapter_config.json", b'{"peft_type":"LORA"}'),
            ("adapter_model.safetensors", b"fixture"),
            ("junk.py", b"ignore"),
        ]:
            entry = tarfile.TarInfo(folder + name)
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    if folder == "../":
        with pytest.raises(ValueError):
            unpack(src, dest)
        assert not dest.exists()
    else:
        unpack(src, dest)
        assert (dest / "adapter_model.safetensors").is_file()
        assert not (dest / "junk.py").exists()
        with pytest.raises(FileExistsError):
            unpack(src, dest)


def test_archive_rejects_mixed_dirs_and_non_dict_config(tmp_path):
    mixed = tmp_path / "mixed.tgz"
    with tarfile.open(mixed, "w:gz") as tar:
        for path_name, data in [
            ("run/adapter_config.json", b'{"peft_type":"LORA"}'),
            ("run/adapter_model.safetensors", b"fixture"),
            ("other/tokenizer.json", b"{}"),
        ]:
            entry = tarfile.TarInfo(path_name)
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    with pytest.raises(ValueError, match="single LoRA checkpoint directory"):
        unpack(mixed, tmp_path / "out_mixed")

    bad_cfg = tmp_path / "bad_cfg.tgz"
    with tarfile.open(bad_cfg, "w:gz") as tar:
        for name, data in [
            ("run/adapter_config.json", json.dumps(["not", "a", "dict"]).encode()),
            ("run/adapter_model.safetensors", b"fixture"),
        ]:
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    with pytest.raises(ValueError, match="LoRA adapter"):
        unpack(bad_cfg, tmp_path / "out_bad")
