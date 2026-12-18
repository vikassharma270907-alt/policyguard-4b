"""Exercise real benchmark, metrics and packaging with deliberately invalid mock predictions."""

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import publish_hf_and_kaggle as release
from src.eval.compare import (
    build_detailed_comparison,
    format_comparison_markdown,
    paired,
    verify_reports,
    wilson,
)
from src.eval.compare import main as compare_main
from src.eval.run_benchmark import main


def test_evaluation_to_staging(tmp_path):
    model = "fixture/base"
    (tmp_path / release.CONFIG).write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "base_model_name_or_path": model,
                "r": 8,
                "lora_alpha": 16,
            }
        )
    )
    (tmp_path / release.WEIGHTS).write_bytes(b"test fixture only")
    run_file = tmp_path / "run.json"
    run_file.write_text(
        json.dumps({"status": "succeeded", "run_id": "fixture", "model": model})
    )
    run_file.write_text(
        json.dumps(
            {
                **release.read_json(run_file),
                "adapter_sha256": release.digest(tmp_path / release.WEIGHTS),
                "config_sha256": release.digest(tmp_path / release.CONFIG),
            }
        )
    )
    with (
        patch("src.inference.loader.load_policyguard_model", return_value=(None, None)),
        patch(
            "src.inference.loader.generate_greedy", return_value="invalid"
        ) as generate,
    ):
        for mode in release.MODES:
            cmd = [
                "benchmark",
                "--mode",
                mode,
                "--output-dir",
                str(tmp_path),
                "--base-model",
                model,
                "--revision",
                "a" * 40,
            ]
            if mode == "tuned":
                cmd.extend(["--adapter-path", str(tmp_path)])
            with patch.object(sys, "argv", cmd):
                main()
        assert generate.call_count == 1200
    facts = release.evidence(tmp_path, run_file, tmp_path, release.Path("data"))
    assert len(facts["rows"].splitlines()) == 9
    assert "100.00" not in facts["rows"]
    predictions = tmp_path / "tuned_test_id_preds.jsonl"
    lines = predictions.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["score"]["error"] = "version-dependent diagnostic"
    lines[0] = json.dumps(first)
    predictions.write_text("\n".join(lines), encoding="utf-8")
    report = verify_reports(tmp_path, release.Path("data"))
    assert report["base_zero_shot"]["test_id"]["delta_points"] == 0
    import argparse

    staged = release.stage(
        argparse.Namespace(
            adapter_dir=tmp_path,
            run_file=run_file,
            eval_dir=tmp_path,
            kaggle_model="fixture/policyguard",
            hf_repo="fixture/policyguard",
        )
    )
    assert (staged / "hf" / "README.md").is_file()
    file = tmp_path / "tuned_summary.json"
    metrics = release.read_json(file)
    metrics["test_id"]["pass_all_count"] = 20
    file.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="Summary mismatch"):
        verify_reports(tmp_path, release.Path("data"))
    file = tmp_path / "base_three_shot_metadata.json"
    file.write_text(
        json.dumps({**release.read_json(file), "few_shot_prefix_sha256": ""})
    )
    with pytest.raises(ValueError, match="incompatible"):
        verify_reports(tmp_path, release.Path("data"))


def test_paired_statistics():
    def rows(values):
        return [
            SimpleNamespace(scenario_id=i, pass_all_checks=x)
            for i, x in enumerate(values)
        ]

    result = paired(rows([False] * 6), rows([True] * 6))
    assert result["mcnemar_exact_two_sided"] == 0.03125
    assert result["delta_points"] == 100
    assert wilson(5, 10) == [23.66, 76.34]
    assert paired(rows([True]), rows([True]))["mcnemar_exact_two_sided"] == 1


@pytest.mark.parametrize("ids", [["POL-01", "POL-01"], ["bad"], ["", "POL-01"]])
def test_malformed_citations(ids):
    from src.schema import PolicyDecision

    with pytest.raises(ValueError, match="unique policy IDs"):
        PolicyDecision(
            decision="DENY_POLICY",
            tool_call=None,
            risk_level="HIGH",
            injection_detected=False,
            explanation="Role denied.",
            cited_policy_ids=ids,
        )


def test_batched_resume_counterfactual_and_detailed_compare(tmp_path):
    data_dir = tmp_path / "data"
    shutil.copytree("data", data_dir)

    # Create a small diagnostic test_counterfactual.jsonl if not yet generated in data/.
    id_rows = [
        json.loads(line)
        for line in (data_dir / "test_id.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    cf_rows = [
        {
            **id_rows[0],
            "id": "cf_0001",
            "split": "test_counterfactual",
            "pair_id": "pair_1",
            "counterfactual_type": "en_hinglish_pair",
            "variant": "en",
            "expected_flip": False,
        },
        {
            **id_rows[0],
            "id": "cf_0002",
            "split": "test_counterfactual",
            "pair_id": "pair_1",
            "counterfactual_type": "en_hinglish_pair",
            "variant": "hinglish",
            "expected_flip": False,
        },
    ]
    (data_dir / "test_counterfactual.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cf_rows) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "eval"
    batch_calls = []

    def fake_batch(model, tokenizer, system_prompt, user_prompts, max_new_tokens=512):
        batch_calls.append(len(user_prompts))
        return ["invalid" for _ in user_prompts]

    with (
        patch("src.inference.loader.load_policyguard_model", return_value=(None, None)),
        patch("src.inference.loader.generate_greedy_batch", side_effect=fake_batch),
    ):
        cmd = [
            "benchmark",
            "--mode",
            "base_zero_shot",
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(out_dir),
            "--max-per-split",
            "4",
            "--batch-size",
            "2",
            "--include-counterfactual",
        ]
        with patch.object(sys, "argv", cmd):
            main()

    # 3 splits * 4 rows / batch_size 2 = 6 batches + 1 batch of 2 counterfactual rows = 7 calls.
    assert batch_calls == [2, 2, 2, 2, 2, 2, 2]
    assert (out_dir / "base_zero_shot_test_counterfactual_preds.jsonl").is_file()
    assert (out_dir / "base_zero_shot_counterfactual_summary.json").is_file()
    summary = json.loads(
        (out_dir / "base_zero_shot_summary.json").read_text(encoding="utf-8")
    )
    assert set(summary) == {"test_id", "test_ood", "test_adversarial"}

    # Resuming an already-finished run should skip regenerating cached splits.
    batch_calls.clear()
    with (
        patch("src.inference.loader.load_policyguard_model", return_value=(None, None)),
        patch("src.inference.loader.generate_greedy_batch", side_effect=fake_batch),
        patch.object(sys, "argv", [*cmd, "--resume"]),
    ):
        main()
    assert batch_calls == []


def test_compare_writes_taxonomy_domain_language_and_markdown(tmp_path):
    model = "Qwen/Qwen3.5-4B"
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "base_model_name_or_path": model,
                "r": 8,
                "lora_alpha": 16,
            }
        ),
        encoding="utf-8",
    )
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")

    def fake_single(
        model_obj, tokenizer, system_prompt, user_prompt, max_new_tokens=512
    ):
        return "invalid"

    eval_dir = tmp_path / "eval"
    with (
        patch("src.inference.loader.load_policyguard_model", return_value=(None, None)),
        patch("src.inference.loader.generate_greedy", side_effect=fake_single),
    ):
        for mode in ("base_zero_shot", "base_three_shot", "tuned"):
            cmd = [
                "benchmark",
                "--mode",
                mode,
                "--output-dir",
                str(eval_dir),
                "--base-model",
                model,
                "--revision",
                "a" * 40,
            ]
            if mode == "tuned":
                cmd.extend(["--adapter-path", str(adapter_dir)])
            with patch.object(sys, "argv", cmd):
                main()

    with patch.object(
        sys, "argv", ["compare", "--eval-dir", str(eval_dir), "--data-dir", "data"]
    ):
        compare_main()

    comp_json = json.loads((eval_dir / "comparison.json").read_text(encoding="utf-8"))
    comp_md = (eval_dir / "comparison.md").read_text(encoding="utf-8")
    assert "error_taxonomy" in comp_json
    assert "by_domain" in comp_json
    assert "by_language" in comp_json
    assert (
        comp_json["error_taxonomy"]["tuned"]["overall"]["counts"]["schema_parse"] == 400
    )
    assert "fintech_upi_ops" in comp_json["by_domain"]["tuned"]
    assert "university_exam_portal" in comp_json["by_domain"]["tuned"]
    assert "hinglish" in comp_json["by_language"]["tuned"]["overall"]
    assert "8-Bucket Error Taxonomy" in comp_md
    assert "Language Parity Breakdown" in comp_md
    assert "Per-Domain Pass-All Breakdown" in comp_md
    assert (
        build_detailed_comparison(eval_dir, Path("data"))["base_zero_shot"]["test_id"][
            "delta_points"
        ]
        == 0
    )
    assert format_comparison_markdown(comp_json) == comp_md
