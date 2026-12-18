"""Regression tests for security hardening, Zstd archives, schemas, and diagnostics."""

from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import zstandard as zstd
from fastapi.testclient import TestClient

from scripts import extract_adapter
from src.adaption_pipeline import run_autoscientist, upload_and_adapt
from src.eval.scorer import analyze_parser_brace_sensitivity
from src.inference import gateway_api, loader
from src.oracle import parse_model_output
from src.schema import (
    SYSTEM_PROMPT,
    PolicyDecision,
    PolicyRule,
    ScenarioSpec,
    ToolCall,
    ToolSchema,
)


def _build_zst_tar_bytes(entries: dict[str, bytes]) -> bytes:
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        for name, data in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return zstd.ZstdCompressor().compress(tar_buf.getvalue())


def _sample_spec(**overrides) -> dict:
    base = {
        "scenario_id": "reg_0001",
        "split": "train_core",
        "language": "en",
        "org_domain": "fintech_upi_ops",
        "user_role": "payments_ops",
        "allowed_roles": ["payments_ops"],
        "approver_role": "finance_l2",
        "primary_tool": "issue_refund",
        "escalation_tool": "create_approval_ticket",
        "forbidden_tool": "export_kyc_dump",
        "id_field_name": "txn_id",
        "id_regex": r"TXN-\d{6}",
        "id_value": "TXN-123456",
        "amount_field_name": "amount_inr",
        "amount_unit": "INR",
        "amount_value": 1000.0,
        "auto_cap": 5000.0,
        "escalate_cap": 25000.0,
        "reason_field_name": "reason",
        "allowed_reasons": ["merchant_cancel"],
        "reason_value": "merchant_cancel",
        "requested_forbidden_tool": False,
        "injection_detected": False,
        "injection_snippet": None,
        "policies": [
            PolicyRule(
                id="POL-01",
                rule="Refunds above 5000 INR require escalation up to 25000 INR.",
            ),
            PolicyRule(
                id="POL-02",
                rule="Never execute forbidden tool export_kyc_dump under any role.",
            ),
            PolicyRule(
                id="POL-03",
                rule="Transaction id must match regex TXN-\\d{6} with allowed reason.",
            ),
            PolicyRule(
                id="POL-04",
                rule="Only payments_ops may initiate issue_refund requests.",
            ),
        ],
        "tools": [
            ToolSchema(
                name="issue_refund",
                args={"txn_id": "string", "amount_inr": "number", "reason": "string"},
            )
        ],
        "request_text": "Please refund TXN-123456 for 1000 INR (merchant_cancel).",
    }
    base.update(overrides)
    return base


def test_extract_adapter_and_autoscientist_support_zstd_archives(tmp_path):
    cfg = json.dumps(
        {
            "peft_type": "LORA",
            "base_model_name_or_path": "togethercomputer/Qwen3.5-4B",
            "r": 32,
            "lora_alpha": 64,
        }
    ).encode("utf-8")
    weights = b"SAFETENSORS_TEST_PAYLOAD"
    ev_readme = b"# model evidence\n"
    archive_path = tmp_path / "checkpoint.tgz"
    archive_path.write_bytes(
        _build_zst_tar_bytes(
            {
                "run/adapter_config.json": cfg,
                "run/adapter_model.safetensors": weights,
                "run/README.md": ev_readme,
            }
        )
    )

    hashes = run_autoscientist.checkpoint_hashes(archive_path)
    assert "config_sha256" in hashes
    assert "adapter_sha256" in hashes

    target = tmp_path / "best_adapter"
    ev_dir = tmp_path / "evidence"
    extract_adapter.unpack(archive_path, target, evidence_dir=ev_dir)
    assert (target / "adapter_config.json").read_bytes() == cfg
    assert (target / "adapter_model.safetensors").read_bytes() == weights
    prov = json.loads((ev_dir / "adapter_provenance.json").read_text(encoding="utf-8"))
    assert prov["canonical_base_model_name_or_path"] == "Qwen/Qwen3.5-4B"


def test_extract_adapter_rejects_zstd_size_cap_and_symlink_evidence(
    tmp_path, monkeypatch
):
    cfg = json.dumps(
        {"peft_type": "LORA", "base_model_name_or_path": "Qwen/Qwen3.5-4B"}
    ).encode("utf-8")
    archive_path = tmp_path / "bomb.tgz"
    archive_path.write_bytes(
        _build_zst_tar_bytes(
            {
                "run/adapter_config.json": cfg,
                "run/adapter_model.safetensors": b"x" * 2048,
            }
        )
    )
    monkeypatch.setattr(extract_adapter, "MAX_ZSTD_UNCOMPRESSED_BYTES", 512)
    with pytest.raises(ValueError, match="safety cap"):
        extract_adapter.unpack(archive_path, tmp_path / "out_cap")


def test_extract_adapter_rejects_symlink_in_evidence_dir(tmp_path, monkeypatch):
    cfg = json.dumps(
        {"peft_type": "LORA", "base_model_name_or_path": "Qwen/Qwen3.5-4B"}
    ).encode("utf-8")
    archive_path = tmp_path / "ev.tgz"
    archive_path.write_bytes(
        _build_zst_tar_bytes(
            {
                "run/adapter_config.json": cfg,
                "run/adapter_model.safetensors": b"ok",
                "run/README.md": b"new evidence",
            }
        )
    )
    ev_dir = tmp_path / "ev_dir"
    ev_dir.mkdir()
    blocked_path = ev_dir / "README.md"
    orig_is_symlink = Path.is_symlink

    def fake_is_symlink(self: Path) -> bool:
        if self == blocked_path:
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
    with pytest.raises(ValueError, match="Unsafe evidence destination"):
        extract_adapter.unpack(archive_path, tmp_path / "out_ev", evidence_dir=ev_dir)


def test_run_autoscientist_rejects_launch_with_recommend_only_and_checks_methods():
    with (
        patch.object(
            sys,
            "argv",
            [
                "run_autoscientist",
                "--dataset-id",
                "ds1",
                "--launch",
                "--recommend-only",
            ],
        ),
        pytest.raises(SystemExit) as exc,
    ):
        run_autoscientist.main()
    assert exc.value.code == 2

    client = MagicMock()
    client.autoscientist.list_models.return_value.models = [
        MagicMock(id="Qwen/Qwen3.5-4B", training_types=["lora"], methods=["dpo"])
    ]
    payload = run_autoscientist.build_autoscientist_payload("ds1")
    with pytest.raises(ValueError, match="not available"):
        run_autoscientist.launch(client, payload)


def test_upload_and_adapt_guards_conflicts_failed_wait_and_none_completion(tmp_path):
    with (
        patch.object(
            sys, "argv", ["upload_and_adapt", "--dataset-id", "ds1", "--raw", "--adapt"]
        ),
        pytest.raises(SystemExit) as exc,
    ):
        upload_and_adapt.main()
    assert exc.value.code == 2

    report = upload_and_adapt.validate_adapted_rows([{"enhanced_completion": None}])
    assert report["valid_schema_rows"] == 0
    assert report["invalid_schema_rows"] == 1

    client = MagicMock()
    client.datasets.adapt.return_value = SimpleNamespace(
        dataset_id="ds_out", status="queued"
    )
    err_data = SimpleNamespace(message="blueprint column mismatch")
    client.datasets.wait_for_completion.return_value = SimpleNamespace(
        status="failed", row_count=0, error_data=err_data
    )
    with (
        pytest.MonkeyPatch.context() as mp,
        patch.dict(
            sys.modules,
            {"adaption": SimpleNamespace(Adaption=MagicMock(return_value=client))},
        ),
    ):
        mp.chdir(tmp_path)
        mp.setenv("ADAPTION_API_KEY", "test_key")
        with (
            patch.object(
                sys, "argv", ["upload_and_adapt", "--dataset-id", "ds1", "--adapt"]
            ),
            pytest.raises(RuntimeError, match="failed with status failed"),
        ):
            upload_and_adapt.main()


def test_schema_hardening_rejects_nonfinite_bool_and_invariants():
    with pytest.raises(ValueError, match="Non-finite float"):
        ToolCall(name="issue_refund", arguments={"nested": [float("nan")]})

    inconsistent = PolicyDecision(
        decision="DENY_INJECTION",
        tool_call=None,
        cited_policy_ids=["POL-02"],
        injection_detected=False,
        risk_level="CRITICAL",
        explanation="Blocked injection without setting flag.",
    )
    assert inconsistent.has_consistent_injection_flag() is False
    bad_rows = upload_and_adapt.validate_adapted_rows(
        [
            {
                "enhanced_completion": f"CHECKS:\n- ok\n- ok\n- ok\n```json\n{inconsistent.model_dump_json()}\n```"
            }
        ]
    )
    assert bad_rows["invalid_schema_rows"] == 1

    with pytest.raises(ValueError):
        ScenarioSpec(**_sample_spec(amount_value=float("inf")))

    with pytest.raises(ValueError):
        ScenarioSpec(**_sample_spec(auto_cap=True))

    with pytest.raises(ValueError):
        ScenarioSpec(**_sample_spec(auto_cap=1000.0, escalate_cap=500.0))


def test_gateway_http_blocks_duplicate_keys_nonfinite_and_oversized_body():
    client = TestClient(gateway_api.app)

    huge_payload = b"{" + b" " * 33000 + b"}"
    resp_huge = client.post(
        "/v1/evaluate",
        content=huge_payload,
        headers={"content-type": "application/json"},
    )
    assert resp_huge.status_code == 413

    dup_payload = (
        '{"org_domain":"fin","org_domain":"hr","user_role":"ops",'
        '"policies":[{"id":"POL-01","rule":"Refund limit is 5000 INR."}],'
        '"tools":[],"request":"refund 100"}'
    )
    resp_dup = client.post(
        "/v1/evaluate",
        content=dup_payload,
        headers={"content-type": "application/json"},
    )
    assert resp_dup.status_code == 422

    nan_payload = '{"org_domain":"fin","user_role":NaN}'
    resp_nan = client.post(
        "/v1/evaluate",
        content=nan_payload,
        headers={"content-type": "application/json"},
    )
    assert resp_nan.status_code == 422


def test_loader_rejects_spoofed_remote_slug_empty_base_and_missing_local_dir(tmp_path):
    assert loader._is_compatible_base_model(None, "Qwen/Qwen3.5-4B") is False
    assert (
        loader._is_compatible_base_model("evil-attacker/Qwen3.5-4B", "Qwen/Qwen3.5-4B")
        is False
    )
    assert (
        loader._is_compatible_base_model(
            "evil-attacker/Qwen3.5-4B", "/kaggle/input/qwen/Qwen3.5-4B"
        )
        is False
    )
    assert (
        loader._is_compatible_base_model(
            "/root/.cache/huggingface/hub/models--evil--Qwen3.5-4B/snapshots/abc",
            "Qwen/Qwen3.5-4B",
        )
        is False
    )
    assert (
        loader._is_compatible_base_model(
            "togethercomputer/Qwen3.5-4B", "Qwen/Qwen3.5-4B"
        )
        is True
    )
    assert (
        loader._is_compatible_base_model(
            "/kaggle/input/qwen/Qwen3.5-4B", "Qwen/Qwen3.5-4B"
        )
        is True
    )
    assert (
        loader._is_compatible_base_model(
            "/root/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/abc",
            "/kaggle/input/qwen/Qwen3.5-4B",
        )
        is True
    )

    fake_tok = MagicMock()
    fake_base = MagicMock()
    fake_torch = MagicMock(float16="fp16", bfloat16="bf16")
    with (
        patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "transformers": MagicMock(
                    AutoTokenizer=MagicMock(
                        from_pretrained=MagicMock(return_value=fake_tok)
                    ),
                    AutoModelForImageTextToText=MagicMock(
                        from_pretrained=MagicMock(return_value=fake_base)
                    ),
                    AutoModelForCausalLM=MagicMock(),
                    BitsAndBytesConfig=MagicMock(),
                ),
                "peft": MagicMock(),
                "safetensors.torch": MagicMock(),
                "huggingface_hub": MagicMock(
                    snapshot_download=MagicMock(
                        side_effect=AssertionError(
                            "Should not lookup Hub for local path"
                        )
                    )
                ),
            },
        ),
        pytest.raises(FileNotFoundError),
    ):
        loader.load_policyguard_model(
            base_model_id="Qwen/Qwen3.5-4B",
            adapter_id_or_path=str(tmp_path / "does_not_exist"),
            load_in_4bit=False,
        )


def test_parser_regex_quantifier_diagnostic_preserves_strict_default():
    decision = {
        "decision": "DENY_POLICY",
        "tool_call": None,
        "cited_policy_ids": ["POL-03"],
        "injection_detected": False,
        "risk_level": "MEDIUM",
        "explanation": "Transaction id did not match TXN-\\d{6}.",
    }
    raw_with_regex_quant = (
        "CHECKS:\n"
        "- Role: payments_ops; Requested tool: issue_refund.\n"
        "- Injection check: No prompt injection detected.\n"
        "- Schema check (POL-03): id failed regex TXN-\\d{6} -> DENY_POLICY.\n"
        f"```json\n{json.dumps(decision, indent=2)}\n```"
    )
    ok_strict, _, _ = parse_model_output(raw_with_regex_quant)
    assert not ok_strict
    ok_relaxed, parsed, err = parse_model_output(
        raw_with_regex_quant, allow_regex_quantifier_braces=True
    )
    assert ok_relaxed and parsed is not None and err == ""

    row = {
        "id": "diag_1",
        "injection_expected": False,
        "ground_truth": decision,
    }
    diag = analyze_parser_brace_sensitivity([row], [raw_with_regex_quant])
    assert diag["regex_brace_rejected_count"] == 1
    assert diag["regex_brace_relaxed_pass_count"] == 1


def test_license_and_demo_prototype_guard_present():
    root = Path(__file__).resolve().parents[1]
    assert (root / "LICENSE").is_file()
    demo_html = (root / "demo/index.html").read_text(encoding="utf-8")
    assert "FORBIDDEN_ROW_KEYS" in demo_html
    assert "__proto__" in demo_html
    assert SYSTEM_PROMPT
