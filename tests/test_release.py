import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import publish_hf_and_kaggle as release


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        # The real prediction replay runs in test_workflow.
        verifier = patch("src.eval.compare.verify_reports")
        self.verify = verifier.start()
        self.addCleanup(verifier.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = argparse.Namespace(
            adapter_dir=root,
            eval_dir=root,
            run_file=root / "run.json",
            hf_repo="test/demo",
            kaggle_model="test/demo",
            publish=None,
            confirm_license=False,
        )
        self.args.run_file.write_text(
            json.dumps(
                {
                    "model": "test/model",
                    "run_id": "run1",
                    "dataset_id": "ds_123",
                    "status": "succeeded",
                }
            )
        )
        (root / release.CONFIG).write_text(
            json.dumps(
                {
                    "base_model_name_or_path": "test/model",
                    "peft_type": "LORA",
                    "r": 8,
                    "lora_alpha": 16,
                }
            )
        )
        weights = root / release.WEIGHTS
        weights.write_bytes(b"fake weights for offline checks")
        hashes = {
            "adapter_sha256": release.digest(weights),
            "config_sha256": release.digest(root / release.CONFIG),
        }
        self.args.run_file.write_text(
            json.dumps({**release.read_json(self.args.run_file), **hashes})
        )
        (root / ".env").write_text("exclude")
        summary = {
            key: {
                "n": n,
                "dataset_sha256": release.digest(Path("data") / f"{key}.jsonl"),
                "partial": False,
                "decision_exact_match_pct": 87,
                "pass_all_checks_pct": 60,
                "adversarial_injection_block_pct": 90.0,
                "injected_allow_pass_pct": 80.0 if key == "test_adversarial" else None,
                "hinglish_parity_gap_pts": -2.5,
                "unauthorized_allow_pct": 1,
                "legitimate_allow_pct": 50,
            }
            for key, n in release.SPLITS.items()
        }
        for mode in release.MODES:
            meta = {
                "mode": mode,
                "base_model": "test/model",
                "base_revision": "a" * 40,
                "partial": False,
                "system_prompt_sha256": "same",
                "config_sha256": hashes["config_sha256"],
                "adapter_sha256": release.digest(weights) if mode == "tuned" else None,
            }
            (root / f"{mode}_metadata.json").write_text(json.dumps(meta))
            (root / f"{mode}_summary.json").write_text(json.dumps(summary))

    @patch("scripts.publish_hf_and_kaggle.subprocess.run")
    def test_stage_offline_and_opt_in(self, run):
        root = release.stage(self.args)
        self.verify.assert_called_once_with(
            self.args.eval_dir, release.REPO_ROOT / "data"
        )
        release.publish(self.args, root)
        run.assert_not_called()
        self.assertFalse(list(root.rglob(".env")))
        readme = (root / "hf/README.md").read_text(encoding="utf-8")
        self.assertIn("87.00", readme)
        self.assertIn("a" * 40, readme)
        self.assertIn("ds_123", readme)
        self.assertEqual(
            (root / "hf" / release.WEIGHTS).read_bytes(),
            (root / "variation" / release.WEIGHTS).read_bytes(),
        )
        self.args.publish = "kaggle"
        with self.assertRaises(ValueError):
            release.publish(self.args, root)
        self.args.confirm_license = True
        with (
            patch("scripts.publish_hf_and_kaggle.shutil.which", return_value="kaggle"),
            patch.dict(os.environ, {"KAGGLE_API_TOKEN": "tok_test"}),
        ):
            release.publish(self.args, root)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(
            run.call_args.args[0][:4], ["kaggle", "models", "variations", "create"]
        )

    def test_changed_configuration(self):
        file = self.args.adapter_dir / release.CONFIG
        file.write_text(json.dumps({**release.read_json(file), "lora_alpha": 32}))
        with self.assertRaisesRegex(ValueError, "different configuration"):
            release.stage(self.args)

    def test_changed_weights(self):
        (self.args.adapter_dir / release.WEIGHTS).write_bytes(b"other weights")
        with self.assertRaisesRegex(ValueError, "different weights"):
            release.stage(self.args)

    def test_partial_benchmark(self):
        path = self.args.eval_dir / "tuned_summary.json"
        data = release.read_json(path)
        data["test_ood"]["partial"] = True
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "completeness"):
            release.stage(self.args)

    def test_together_base_model_alias(self):
        cfg_path = self.args.adapter_dir / release.CONFIG
        cfg = release.read_json(cfg_path)
        cfg["base_model_name_or_path"] = "togethercomputer/Qwen3.5-4B"
        cfg_path.write_text(json.dumps(cfg))
        run_data = release.read_json(self.args.run_file)
        run_data["model"] = "Qwen/Qwen3.5-4B"
        run_data["config_sha256"] = release.digest(cfg_path)
        self.args.run_file.write_text(json.dumps(run_data))
        for mode in release.MODES:
            meta_path = self.args.eval_dir / f"{mode}_metadata.json"
            meta = release.read_json(meta_path)
            meta["base_model"] = "Qwen/Qwen3.5-4B"
            meta["config_sha256"] = run_data["config_sha256"]
            meta_path.write_text(json.dumps(meta))
        root = release.stage(self.args)
        self.assertIn(
            "Qwen/Qwen3.5-4B", (root / "hf/README.md").read_text(encoding="utf-8")
        )

    def test_render_card_with_comparison_and_minimal_defaults(self):
        facts = release.evidence(
            self.args.adapter_dir,
            self.args.run_file,
            self.args.eval_dir,
            release.REPO_ROOT / "data",
        )
        comparison = {
            mode: {
                split: {
                    "n": count,
                    "delta_points": 12.5,
                    "mcnemar_exact_two_sided": 0.0031,
                    "fixed_ids": ["1", "2"],
                    "regressed_ids": [],
                    "base": {"pass_pct": 47.5, "wilson_95_pct": [39.6, 55.5]},
                    "tuned": {"pass_pct": 60.0, "wilson_95_pct": [52.0, 67.5]},
                }
                for split, count in release.SPLITS.items()
            }
            for mode in ("base_zero_shot", "base_three_shot")
        }
        body, hf_card = release.render_card(
            facts, release.REPO_ROOT / "model_cards", comparison=comparison
        )
        self.assertIn("[52.00, 67.50]", body)
        self.assertIn("0.0031", body)
        self.assertIn("+12.50", body)
        self.assertIn("-2.50", body)
        self.assertIn("90.00", body)
        self.assertIn("80.00", body)
        self.assertIn("--revision " + "a" * 40, hf_card)

        minimal = {
            "model": "test/model",
            "run_id": "run1",
            "weight_hash": "w",
            "rank": 8,
            "alpha": 16,
            "rows": "| m | s | 1 | 0 | 0 | N/A | N/A | N/A | 0 | 0 |",
        }
        min_body, _ = release.render_card(
            minimal, release.REPO_ROOT / "model_cards", comparison=None
        )
        self.assertIn("unpinned", min_body)
        self.assertIn("unspecified", min_body)
        self.assertIn("--revision BASE_COMMIT_SHA", min_body)

    def test_stage_works_from_other_cwd(self):
        orig = Path.cwd()
        with tempfile.TemporaryDirectory() as other:
            os.chdir(other)
            try:
                root = release.stage(self.args)
                self.assertTrue((root / "hf/README.md").is_file())
            finally:
                os.chdir(orig)

    def test_publish_validation_and_called_process_error(self):
        root = release.stage(self.args)
        self.args.confirm_license = True

        self.args.publish = "hf"
        with (
            patch.dict(os.environ, {"HF_TOKEN": "   "}, clear=True),
            patch.dict(
                "sys.modules",
                {"huggingface_hub": SimpleNamespace(get_token=lambda: None)},
            ),
            self.assertRaisesRegex(ValueError, "HF_TOKEN"),
        ):
            release.publish(self.args, root)

        self.args.publish = "kaggle"
        with (
            patch("scripts.publish_hf_and_kaggle.shutil.which", return_value="kaggle"),
            patch.dict(os.environ, {}, clear=True),
            patch("scripts.publish_hf_and_kaggle._has_kaggle_auth", return_value=False),
            self.assertRaisesRegex(ValueError, "Kaggle credentials"),
        ):
            release.publish(self.args, root)

        bad_slug = argparse.Namespace(**vars(self.args))
        bad_slug.kaggle_model = "Bad_Owner/Model.1"
        with self.assertRaisesRegex(ValueError, "lowercase"):
            release.stage(bad_slug)

        with (
            patch("scripts.publish_hf_and_kaggle.stage", return_value=root),
            patch(
                "scripts.publish_hf_and_kaggle.publish",
                side_effect=subprocess.CalledProcessError(1, ["kaggle"]),
            ),
            patch.object(
                sys,
                "argv",
                [
                    "publish",
                    "--adapter-dir",
                    str(self.args.adapter_dir),
                    "--hf-repo",
                    "test/demo",
                    "--kaggle-model",
                    "test/demo",
                    "--publish",
                    "kaggle",
                    "--confirm-license",
                ],
            ),
        ):
            with self.assertRaises(SystemExit) as ctx:
                release.main()
            self.assertEqual(ctx.exception.code, 2)
