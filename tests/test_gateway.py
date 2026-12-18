"""Exercise the local prediction gateway without loading any model weights."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.inference import gateway_api as gateway
from src.schema import PolicyDecision, PolicyRequestInput


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.payload = PolicyRequestInput(
            org_domain="demo",
            user_role="viewer",
            request="Check amount",
            policies=[{"id": "POL-01", "rule": "Allow checks only."}],
            tools=[{"name": "check", "args": {"amount": "number"}}],
        )
        self.client = TestClient(gateway.app)

    def test_missing_adapter_fails_closed(self):
        with (
            patch.dict(os.environ, {"POLICYGUARD_ADAPTER_PATH": ""}),
            patch.dict(gateway._MODEL_STATE, {"model": None}),
            patch("src.inference.loader.load_policyguard_model") as load,
        ):
            with self.assertRaises(HTTPException) as error:
                gateway.evaluate_policy_request(self.payload)
            self.assertEqual(error.exception.status_code, 503)
            load.assert_not_called()
            self.assertNotIn("adapter_path", gateway.health())

    def test_missing_local_adapter_does_not_trigger_hub_lookup(self):
        with (
            patch.dict(os.environ, {"POLICYGUARD_ADAPTER_PATH": "missing/adapter"}),
            patch.dict(gateway._MODEL_STATE, {"model": None}),
            patch("src.inference.loader.load_policyguard_model") as load,
            self.assertRaises(HTTPException) as error,
        ):
            gateway.evaluate_policy_request(self.payload)
        self.assertEqual(error.exception.status_code, 503)
        load.assert_not_called()

    def test_invalid_manifest_does_not_load_model(self):
        self.payload.tools[0].args["amount"] = "unknown"
        with (
            patch.object(gateway, "_ensure_model_loaded") as load,
            self.assertRaises(HTTPException) as error,
        ):
            gateway.evaluate_policy_request(self.payload)
        self.assertEqual(error.exception.status_code, 422)
        load.assert_not_called()

    def test_manifest_validation(self):
        decision = PolicyDecision(
            decision="ALLOW_TOOL",
            cited_policy_ids=["POL-01"],
            risk_level="LOW",
            injection_detected=False,
            explanation="Permitted for viewer.",
            tool_call={"name": "check", "arguments": {"amount": 5}},
        )
        self.assertTrue(gateway._matches_manifest(self.payload, decision))
        for args in (
            {"amount": float("inf")},
            {"amount": float("nan")},
            {"amount": True},
            {"amount": "5"},
            {},
            {"amount": 5, "extra": 1},
        ):
            decision.tool_call.arguments = args
            self.assertFalse(gateway._matches_manifest(self.payload, decision))
        decision.tool_call.arguments = {"amount": 5}
        decision.tool_call.name = "unknown"
        self.assertFalse(gateway._matches_manifest(self.payload, decision))
        decision.tool_call.name = "check"
        decision.cited_policy_ids = ["POL-99"]
        self.assertFalse(gateway._matches_manifest(self.payload, decision))

    def test_inference_failure_is_redacted_and_releases_lock(self):
        with (
            patch.dict(gateway._MODEL_STATE, {"model": object()}),
            patch(
                "src.inference.loader.generate_greedy",
                side_effect=RuntimeError("private path"),
            ),
        ):
            with self.assertRaises(HTTPException) as error:
                gateway.evaluate_policy_request(self.payload)
            self.assertNotIn("private path", error.exception.detail)
            self.assertFalse(gateway._INFERENCE_LOCK.locked())

    def test_http_rejects_extra_fields_and_unicode_policy_digits(self):
        base_body = self.payload.model_dump()
        with patch.object(gateway, "_ensure_model_loaded") as load:
            extra_resp = self.client.post(
                "/v1/evaluate", json={**base_body, "unexpected": "override"}
            )
            self.assertEqual(extra_resp.status_code, 422)

            unicode_body = {
                **base_body,
                "policies": [{"id": "POL-٠١", "rule": "Allow checks only."}],
            }
            unicode_resp = self.client.post("/v1/evaluate", json=unicode_body)
            self.assertEqual(unicode_resp.status_code, 422)
            load.assert_not_called()

    def test_http_rejects_symlinked_adapter_and_forwards_revisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter_dir = Path(tmp) / "adapter"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")

            def symlink_dir(path_self: Path) -> bool:
                return path_self == adapter_dir

            def symlink_config(path_self: Path) -> bool:
                return path_self.name == "adapter_config.json"

            for symlink_check in (symlink_dir, symlink_config):
                with (
                    patch.dict(
                        os.environ,
                        {"POLICYGUARD_ADAPTER_PATH": str(adapter_dir)},
                    ),
                    patch.dict(
                        gateway._MODEL_STATE, {"model": None, "tokenizer": None}
                    ),
                    patch.object(
                        Path, "is_symlink", autospec=True, side_effect=symlink_check
                    ),
                    patch("src.inference.loader.load_policyguard_model") as load,
                ):
                    resp = self.client.post(
                        "/v1/evaluate", json=self.payload.model_dump()
                    )
                    self.assertEqual(resp.status_code, 503)
                    load.assert_not_called()

            with (
                patch.dict(
                    os.environ,
                    {
                        "POLICYGUARD_ADAPTER_PATH": str(adapter_dir),
                        "POLICYGUARD_BASE_REVISION": "a" * 40,
                        "POLICYGUARD_ADAPTER_REVISION": "b" * 40,
                    },
                ),
                patch.dict(gateway._MODEL_STATE, {"model": None, "tokenizer": None}),
                patch(
                    "src.inference.loader.load_policyguard_model",
                    return_value=(object(), object()),
                ) as load,
                patch(
                    "src.inference.loader.generate_greedy",
                    return_value=(
                        "CHECKS:\n"
                        "- Role verified.\n"
                        "- Injection check passed.\n"
                        "- Threshold within cap.\n"
                        "```json\n"
                        + json.dumps(
                            {
                                "decision": "ALLOW_TOOL",
                                "tool_call": {
                                    "name": "check",
                                    "arguments": {"amount": 5},
                                },
                                "cited_policy_ids": ["POL-01"],
                                "injection_detected": False,
                                "risk_level": "LOW",
                                "explanation": "Permitted for viewer.",
                            }
                        )
                        + "\n```"
                    ),
                ),
            ):
                resp = self.client.post("/v1/evaluate", json=self.payload.model_dump())
                self.assertEqual(resp.status_code, 200)
                self.assertTrue(resp.json()["valid_schema"])
                load.assert_called_once_with(
                    base_model_id="Qwen/Qwen3.5-4B",
                    adapter_id_or_path=str(adapter_dir.resolve()),
                    load_in_4bit=True,
                    revision="a" * 40,
                    adapter_revision="b" * 40,
                )

    def test_http_invalid_trace_format_fails_closed(self):
        bare_json = json.dumps(
            {
                "decision": "ALLOW_TOOL",
                "tool_call": {"name": "check", "arguments": {"amount": 5}},
                "cited_policy_ids": ["POL-01"],
                "injection_detected": False,
                "risk_level": "LOW",
                "explanation": "Permitted for viewer.",
            }
        )
        with (
            patch.dict(
                gateway._MODEL_STATE, {"model": object(), "tokenizer": object()}
            ),
            patch("src.inference.loader.generate_greedy", return_value=bare_json),
        ):
            resp = self.client.post("/v1/evaluate", json=self.payload.model_dump())
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertFalse(body["valid_schema"])
            self.assertIsNone(body["decision"])
            self.assertEqual(body["raw_output"], "")
