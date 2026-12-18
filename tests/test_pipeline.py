import hashlib
import io
import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.adaption_pipeline import run_autoscientist as run
from src.adaption_pipeline import upload_and_adapt as data
from src.eval import run_benchmark


class PipelineTests(unittest.TestCase):
    def test_training_only(self):
        with tempfile.TemporaryDirectory() as d:
            staged = Path(d) / "clean.jsonl"
            with self.assertRaises(ValueError):
                data.stage_training(Path("data/test_id.jsonl"), staged)
            n = data.stage_training(Path("data/train_adaption_upload.jsonl"), staged)
            self.assertEqual(n, 3100)
            with staged.open(encoding="utf-8") as f:
                self.assertTrue(
                    all(set(json.loads(row)) == {"prompt", "completion"} for row in f)
                )
            client = MagicMock()
            client.datasets.upload_file.return_value.dataset_id = "d"
            client.datasets.wait_for_completion.return_value.status = "succeeded"
            self.assertEqual(data.upload(client, staged, True), "d")
            client.datasets.upload_file.assert_called_once_with(
                str(staged),
                processing_mode="raw",
                column_mapping={"prompt": "prompt", "completion": "completion"},
            )
            client.datasets.wait_for_completion.assert_called_once_with("d")

    def test_preview_is_offline(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("sys.argv", ["run", "--dataset-id", "d"]),
        ):
            run.main()

    def test_launch_checks(self):
        client = MagicMock()
        client.autoscientist.list_models.return_value.models = [
            MagicMock(id="Qwen/Qwen3.5-4B", training_types=["lora"])
        ]
        dataset = client.datasets.get_status.return_value
        payload = run.build_autoscientist_payload("d")
        self.assertEqual(payload["max_iterations"], 1)
        self.assertEqual(payload["augmentation_domain_rows"], 0)
        with self.assertRaises(ValueError):
            run.build_autoscientist_payload("d", lora_alpha=17)
        dataset.status = "awaiting_input"
        with self.assertRaises(RuntimeError):
            run.launch(client, payload)
        dataset.status, dataset.row_count = "succeeded", 999
        with self.assertRaises(ValueError):
            run.launch(client, payload)
        client.autoscientist.create.assert_not_called()
        dataset.row_count = 2400
        run.launch(client, payload)
        client.autoscientist.create.assert_called_once_with(**payload)

    def test_stream_and_reject_partial(self):
        client = MagicMock()
        resp = client.autoscientist.with_streaming_response.download.return_value.__enter__.return_value

        def write(path):
            with tarfile.open(path, "w:gz") as tgz:
                for name in ("adapter_config.json", "adapter_model.safetensors"):
                    entry = tarfile.TarInfo("checkpoint/" + name)
                    entry.size = 2
                    tgz.addfile(entry, io.BytesIO(b"{}"))

        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            resp.stream_to_file.side_effect = write
            digest, hashes = run.download(client, "one", dest)
            self.assertEqual(hashes["config_sha256"], hashlib.sha256(b"{}").hexdigest())
            archive = dest / "policyguard_one.tgz"
            self.assertEqual(digest, hashlib.sha256(archive.read_bytes()).hexdigest())
            resp.stream_to_file.side_effect = lambda path: Path(path).write_bytes(
                b"broken"
            )
            with self.assertRaises(tarfile.ReadError):
                run.download(client, "one", dest)
            self.assertEqual(digest, hashlib.sha256(archive.read_bytes()).hexdigest())

    def test_preflight_rejects_substituted_upload(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            upload = root / "train_adaption_upload.jsonl"
            core = root / "train_core.jsonl"
            core.write_text(
                json.dumps(
                    {"split": "train_core", "prompt": "train", "completion": "c"}
                )
            )
            upload.write_text(json.dumps({"prompt": "held out", "completion": "c"}))
            manifest = {
                "splits": {
                    "train_core": {
                        "rows": 1,
                        "sha256": hashlib.sha256(core.read_bytes()).hexdigest(),
                    }
                },
                "adaption_upload_file": {
                    "rows": 1,
                    "sha256": hashlib.sha256(upload.read_bytes()).hexdigest(),
                    "file": upload.name,
                    "contains_test_data": False,
                },
            }
            (root / "dataset_manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "differs from training"):
                data.stage_training(upload, root / "staged.jsonl")

    def test_repeat_requires_explicit_opt_in(self):
        payload = run.build_autoscientist_payload("dataset")
        self.assertEqual(payload["data_format"], "instruction")
        with tempfile.TemporaryDirectory() as d, patch.object(run, "launch") as launch:
            launch.return_value.id = "job1"
            self.assertEqual(run.launch_once(None, payload, Path(d)), "job1")
            with self.assertRaisesRegex(ValueError, "--resume job1"):
                run.launch_once(None, payload, Path(d))
            launch.assert_called_once()
            launch.return_value.id = "job2"
            self.assertEqual(
                run.launch_once(None, payload, Path(d), repeat=True), "job2"
            )

    def test_mixed_checkpoints_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "mixed.tgz"
            with tarfile.open(path, "w:gz") as archive:
                for name in ("a/adapter_config.json", "b/adapter_model.safetensors"):
                    entry = tarfile.TarInfo(name)
                    entry.size = 2
                    archive.addfile(entry, io.BytesIO(b"{}"))
            with self.assertRaisesRegex(ValueError, "checkpoint paths"):
                run.checkpoint_hashes(path)

    def test_upload_wait_and_no_wait_cli(self):
        repo_root = Path(__file__).resolve().parents[1]
        data_file = repo_root / "data" / "train_adaption_upload.jsonl"
        client = MagicMock()
        client.datasets.upload_file.return_value = SimpleNamespace(
            dataset_id="ds_raw", status="pending"
        )
        client.datasets.wait_for_completion.return_value = SimpleNamespace(
            status="succeeded", error_data=None
        )
        fake_adaption = SimpleNamespace(Adaption=MagicMock(return_value=client))

        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict("os.environ", {"ADAPTION_API_KEY": "test_key"}, clear=False),
            patch.dict("sys.modules", {"adaption": fake_adaption}),
        ):
            old_cwd = Path.cwd()
            try:
                os.chdir(d)
                with patch(
                    "sys.argv",
                    ["upload", "--file", str(data_file), "--upload", "--raw"],
                ):
                    data.main()
                meta = json.loads(
                    Path("outputs/adaption_dataset.json").read_text(encoding="utf-8")
                )
                self.assertEqual(meta["dataset_id"], "ds_raw")
                self.assertEqual(meta["status"], "succeeded")
                client.datasets.wait_for_completion.assert_called_once_with("ds_raw")

                client.datasets.wait_for_completion.reset_mock()
                with patch(
                    "sys.argv",
                    [
                        "upload",
                        "--file",
                        str(data_file),
                        "--upload",
                        "--raw",
                        "--no-wait",
                    ],
                ):
                    data.main()
                meta_nowait = json.loads(
                    Path("outputs/adaption_dataset.json").read_text(encoding="utf-8")
                )
                self.assertEqual(meta_nowait["status"], "pending")
                client.datasets.wait_for_completion.assert_not_called()

                client.datasets.wait_for_completion.return_value = SimpleNamespace(
                    status="failed",
                    error_data=SimpleNamespace(message="bad schema"),
                )
                with (
                    patch(
                        "sys.argv",
                        ["upload", "--file", str(data_file), "--upload", "--raw"],
                    ),
                    self.assertRaisesRegex(RuntimeError, "bad schema"),
                ):
                    data.main()
            finally:
                os.chdir(old_cwd)

    def test_autoscientist_persists_best_hyperparams(self):
        client = MagicMock()
        completed = SimpleNamespace(
            id="run_ok",
            status="succeeded",
            model="Qwen/Qwen3.5-4B",
            dataset_id="ds_1",
            iterations_completed=2,
            best_win_rate=0.81,
            download_available=True,
            best_hyperparams=SimpleNamespace(
                model_dump=lambda exclude_none=True: {
                    "learning_rate": 1e-4,
                    "lora_r": 16,
                    "n_epochs": 3,
                }
            ),
        )
        client.autoscientist.wait_for_completion.return_value = completed
        resp = client.autoscientist.with_streaming_response.download.return_value.__enter__.return_value

        def write(path):
            with tarfile.open(path, "w:gz") as tgz:
                for name in ("adapter_config.json", "adapter_model.safetensors"):
                    entry = tarfile.TarInfo("checkpoint/" + name)
                    entry.size = 2
                    tgz.addfile(entry, io.BytesIO(b"{}"))

        resp.stream_to_file.side_effect = write
        fake_adaption = SimpleNamespace(Adaption=MagicMock(return_value=client))

        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict("os.environ", {"ADAPTION_API_KEY": "test_key"}, clear=False),
            patch.dict("sys.modules", {"adaption": fake_adaption}),
        ):
            old_cwd = Path.cwd()
            try:
                os.chdir(d)
                with patch("sys.argv", ["run", "--resume", "run_ok"]):
                    run.main()
                summary = json.loads(
                    Path("outputs/autoscientist_summary.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(
                    summary["best_hyperparams"],
                    {"learning_rate": 1e-4, "lora_r": 16, "n_epochs": 3},
                )
            finally:
                os.chdir(old_cwd)

    def test_benchmark_resolves_revision_without_commit_hash_attr(self):
        repo_data = Path(__file__).resolve().parents[1] / "data"
        fake_sha = "c" * 40
        fake_api = MagicMock()
        fake_api.model_info.return_value = SimpleNamespace(sha=fake_sha)
        fake_hf = SimpleNamespace(HfApi=MagicMock(return_value=fake_api))
        model_without_commit_hash = SimpleNamespace(config=SimpleNamespace())

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("sys.modules", {"huggingface_hub": fake_hf}),
            patch(
                "src.inference.loader.load_policyguard_model",
                return_value=(model_without_commit_hash, None),
            ) as load_mock,
            patch("src.inference.loader.generate_greedy", return_value="invalid"),
            patch(
                "sys.argv",
                [
                    "run_benchmark",
                    "--mode",
                    "base_zero_shot",
                    "--data-dir",
                    str(repo_data),
                    "--output-dir",
                    tmp,
                ],
            ),
            patch("builtins.print"),
        ):
            run_benchmark.main()
            self.assertEqual(load_mock.call_args.kwargs["revision"], fake_sha)
            meta = json.loads(
                (Path(tmp) / "base_zero_shot_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(meta["base_revision"], fake_sha)
            self.assertFalse(meta["partial"])

    def test_benchmark_incremental_resume(self):
        repo_data = Path(__file__).resolve().parents[1] / "data"
        rev = "a" * 40
        calls = {"n": 0}

        def fail_second(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("simulated T4 timeout")
            return "first_row_output"

        with tempfile.TemporaryDirectory() as tmp:
            base_args = [
                "run_benchmark",
                "--mode",
                "base_zero_shot",
                "--data-dir",
                str(repo_data),
                "--output-dir",
                tmp,
                "--max-per-split",
                "2",
                "--revision",
                rev,
            ]
            with (
                patch(
                    "src.inference.loader.load_policyguard_model",
                    return_value=(None, None),
                ),
                patch("src.inference.loader.generate_greedy", side_effect=fail_second),
                patch("sys.argv", base_args),
                patch("builtins.print"),
                self.assertRaisesRegex(RuntimeError, "simulated T4 timeout"),
            ):
                run_benchmark.main()

    def test_adapt_request_and_validation(self):
        req = data.build_adapt_request("ds_abc", estimate=True)
        self.assertTrue(req["estimate"])
        self.assertFalse(req["recipe_specification"]["recipes"]["prompt_rephrase"])
        self.assertEqual(req["training_type"], "instruction_dataset")
        valid_row = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "data"
                / "train_adaption_upload.jsonl"
            )
            .read_text(encoding="utf-8")
            .splitlines()[0]
        )
        ok_report = data.validate_adapted_rows([valid_row])
        self.assertEqual(ok_report["valid_schema_rows"], 1)
        self.assertEqual(ok_report["invalid_schema_rows"], 0)
        bad_report = data.validate_adapted_rows([{"completion": "not json"}])
        self.assertEqual(bad_report["invalid_schema_rows"], 1)

    def test_auto_hyperparams_and_recommend_only(self):
        payload = run.build_autoscientist_payload(
            "ds_auto",
            max_iterations=3,
            augmentation_domain_rows=1200,
            augmentation_general_rows=800,
            target_win_rate=0.9,
            auto_hyperparams=True,
        )
        self.assertNotIn("hyperparams", payload)
        self.assertEqual(payload["max_iterations"], 3)
        self.assertEqual(payload["augmentation_domain_rows"], 1200)
        self.assertEqual(payload["target_win_rate"], 0.9)

        client = MagicMock()
        client.autoscientist.recommend_hyperparams.return_value = SimpleNamespace(
            model_dump=lambda exclude_none=True: {"lora_r": 32, "n_epochs": 2}
        )
        fake_adaption = SimpleNamespace(Adaption=MagicMock(return_value=client))
        with (
            patch.dict("os.environ", {"ADAPTION_API_KEY": "test_key"}, clear=False),
            patch.dict("sys.modules", {"adaption": fake_adaption}),
            patch(
                "sys.argv",
                ["run", "--dataset-id", "ds_auto", "--recommend-only"],
            ),
            patch("builtins.print"),
        ):
            run.main()
        client.autoscientist.recommend_hyperparams.assert_called_once()
        client.autoscientist.create.assert_not_called()
