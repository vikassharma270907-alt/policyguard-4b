"""Unit tests for Qwen3.5-4B LoRA key remapping and AutoScientist config validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.adaption_pipeline.run_autoscientist import build_autoscientist_payload
from src.inference.loader import (
    _is_compatible_base_model,
    _verify_adapter,
    generate_greedy,
    generate_greedy_batch,
    load_policyguard_model,
    remap_qwen35_adapter_keys,
)


class TestLoaderAndAdaptionConfig(unittest.TestCase):
    def test_reject_partial_or_colliding_keys(self):
        keys = ["model.lora_A.weight", "model.lora_B.weight"]
        result = SimpleNamespace(
            missing_keys=["model.base_layer.weight"], unexpected_keys=[]
        )
        _verify_adapter(keys, result)
        with self.assertRaises(ValueError):
            _verify_adapter(keys[:1], result)
        for bad_keys in (
            keys + ["model.base_layer.weight"],
            [keys[0], "other.lora_B.weight"],
        ):
            with self.assertRaises(ValueError):
                _verify_adapter(bad_keys, result)
        result.missing_keys.append("model.lora_B.default.weight")
        with self.assertRaises(RuntimeError):
            _verify_adapter(keys, result)
        with self.assertRaises(ValueError):
            remap_qwen35_adapter_keys(
                {"model.layers.0": 1, "model.language_model.layers.0": 2}
            )

    def test_greedy_prompt_format(self):
        model, tokenizer = MagicMock(), MagicMock()
        inputs = {"input_ids": SimpleNamespace(shape=(1, 2))}
        tokenizer.return_value.to.return_value = inputs
        model.generate.return_value = [[11, 22, 33]]
        with patch.dict("sys.modules", {"torch": MagicMock()}):
            generate_greedy(model, tokenizer, "system", "request")
        self.assertFalse(
            tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"]
        )
        self.assertFalse(tokenizer.call_args.kwargs["add_special_tokens"])
        self.assertFalse(model.generate.call_args.kwargs["do_sample"])
        self.assertIsNone(model.generate.call_args.kwargs["top_k"])
        self.assertIsNone(model.generate.call_args.kwargs["temperature"])
        self.assertIsNone(model.generate.call_args.kwargs["top_p"])
        tokenizer.decode.assert_called_once_with([33], skip_special_tokens=True)

    def test_bidirectional_qwen35_key_remap_and_target_keys(self) -> None:
        causal_sd = {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight": "a",
            "base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight": "b",
        }
        to_mm = remap_qwen35_adapter_keys(causal_sd, target_is_multimodal=True)
        self.assertIn(
            "base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
            to_mm,
        )
        self.assertIn(
            "base_model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
            to_mm,
        )

        # Inspecting target_keys handles base_model.model.model.language_model.layers vs base_model.model.layers
        target_keys = [
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.default.weight",
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.default.weight",
        ]
        matched = remap_qwen35_adapter_keys(
            causal_sd, target_is_multimodal=False, target_keys=target_keys
        )
        self.assertIn(
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
            matched,
        )
        with self.assertRaises(ValueError):
            remap_qwen35_adapter_keys(
                {"model.layers.0": 1, "model.language_model.layers.0": 2},
                target_is_multimodal=True,
            )

    def test_base_model_alias_and_mismatch_rejection(self) -> None:
        self.assertTrue(
            _is_compatible_base_model("togethercomputer/Qwen3.5-4B", "Qwen/Qwen3.5-4B")
        )
        self.assertTrue(
            _is_compatible_base_model(
                "/kaggle/input/qwen/Qwen3.5-4B", "Qwen/Qwen3.5-4B"
            )
        )
        self.assertTrue(
            _is_compatible_base_model(
                "/root/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/abc123",
                "Qwen/Qwen3.5-4B",
            )
        )
        self.assertFalse(_is_compatible_base_model("Qwen/Qwen3-4B", "Qwen/Qwen3.5-4B"))
        self.assertFalse(
            _is_compatible_base_model("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-4B")
        )
        self.assertFalse(
            _is_compatible_base_model(
                "meta-llama/Llama-3.2-3B-Instruct", "Qwen/Qwen3.5-4B"
            )
        )

    def test_generate_greedy_batch_left_padding_and_parity(self) -> None:
        model, tokenizer = MagicMock(), MagicMock()
        tokenizer.padding_side = "right"
        tokenizer.pad_token_id = None
        tokenizer.eos_token_id = 248044
        tokenizer.apply_chat_template.side_effect = lambda msgs, **_: msgs[1]["content"]
        tokenizer.return_value.to.return_value = {
            "input_ids": SimpleNamespace(shape=(2, 4))
        }
        model.generate.return_value = [
            [0, 0, 10, 11, 101, 102],
            [20, 21, 22, 23, 201, 202],
        ]
        tokenizer.decode.side_effect = lambda ids, **_: f"decoded:{list(ids)}"
        with patch.dict("sys.modules", {"torch": MagicMock()}) as modules:
            fake_torch = modules["torch"]
            outputs = generate_greedy_batch(
                model, tokenizer, "system", ["req1", "req2"], max_new_tokens=64
            )
            fake_torch.inference_mode.assert_called_once()
        self.assertEqual(outputs, ["decoded:[101, 102]", "decoded:[201, 202]"])
        self.assertEqual(tokenizer.padding_side, "right")
        self.assertIsNone(tokenizer.pad_token_id)
        self.assertTrue(tokenizer.call_args.kwargs["padding"])
        self.assertFalse(tokenizer.call_args.kwargs["add_special_tokens"])
        self.assertEqual(model.generate.call_args.kwargs["pad_token_id"], 248044)
        self.assertIsNone(model.generate.call_args.kwargs["top_k"])
        self.assertFalse(model.generate.call_args.kwargs["do_sample"])

        # Single-item batch delegates cleanly with exact single-row parity
        with patch(
            "src.inference.loader.generate_greedy", return_value="single-ok"
        ) as single_mock:
            self.assertEqual(
                generate_greedy_batch(
                    model, tokenizer, "sys", ["one"], max_new_tokens=32
                ),
                ["single-ok"],
            )
            single_mock.assert_called_once_with(
                model, tokenizer, "sys", "one", max_new_tokens=32
            )

    def test_qwen35_multimodal_key_remap(self) -> None:
        raw_sd = {
            "base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": "t1",
            "base_model.model.model.language_model.layers.12.mlp.gate_proj.lora_B.weight": "t2",
        }
        preserved = remap_qwen35_adapter_keys(raw_sd, target_is_multimodal=True)
        self.assertEqual(preserved, raw_sd)

        remapped = remap_qwen35_adapter_keys(raw_sd, target_is_multimodal=False)
        self.assertIn(
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight", remapped
        )
        self.assertIn(
            "base_model.model.model.layers.12.mlp.gate_proj.lora_B.weight", remapped
        )
        self.assertNotIn(
            "base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
            remapped,
        )
        self.assertNotIn(
            "base_model.model.model.language_model.layers.12.mlp.gate_proj.lora_B.weight",
            remapped,
        )

    def test_greedy_pad_token_fallback(self) -> None:
        for eos_val in (248044, [248044, 248046]):
            model, tokenizer = MagicMock(), MagicMock()
            tokenizer.pad_token_id = None
            tokenizer.eos_token_id = eos_val
            inputs = {"input_ids": SimpleNamespace(shape=(1, 2))}
            tokenizer.return_value.to.return_value = inputs
            model.generate.return_value = [[11, 22, 33]]
            with patch.dict("sys.modules", {"torch": MagicMock()}):
                generate_greedy(model, tokenizer, "system", "request")
            self.assertEqual(model.generate.call_args.kwargs["pad_token_id"], 248044)

    def test_togethercomputer_alias_and_adapter_revision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter_dir = Path(tmp) / "adapter"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter_dir / "adapter_model.safetensors").write_bytes(b"0")

            peft_cfg = SimpleNamespace(
                peft_type="LORA",
                base_model_name_or_path="togethercomputer/Qwen3.5-4B",
                inference_mode=False,
            )
            fake_peft = MagicMock()
            fake_peft.PeftConfig.from_pretrained.return_value = peft_cfg
            fake_peft.set_peft_model_state_dict.return_value = SimpleNamespace(
                missing_keys=[], unexpected_keys=[]
            )
            fake_hf_hub = MagicMock()
            fake_hf_hub.snapshot_download.return_value = str(adapter_dir)
            fake_safetensors = MagicMock()
            fake_safetensors.load_file.return_value = {
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": "a",
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": "b",
            }
            fake_transformers = MagicMock()
            fake_torch = MagicMock()

            modules = {
                "torch": fake_torch,
                "transformers": fake_transformers,
                "huggingface_hub": fake_hf_hub,
                "peft": fake_peft,
                "safetensors.torch": fake_safetensors,
            }
            with patch.dict("sys.modules", modules):
                load_policyguard_model(
                    base_model_id="Qwen/Qwen3.5-4B",
                    adapter_id_or_path="owner/policyguard-lora",
                    revision="a" * 40,
                    adapter_revision="b" * 40,
                )
                fake_hf_hub.snapshot_download.assert_called_once_with(
                    "owner/policyguard-lora",
                    revision="b" * 40,
                    allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
                )
                peft_cfg.base_model_name_or_path = "meta-llama/Llama-3.2-3B-Instruct"
                with self.assertRaisesRegex(ValueError, "does not match"):
                    load_policyguard_model(
                        base_model_id="Qwen/Qwen3.5-4B",
                        adapter_id_or_path=str(adapter_dir),
                    )

    def test_autoscientist_payload_respects_platform_constraints(self) -> None:
        payload = build_autoscientist_payload(
            "ds_123", lora_r=16, lora_alpha=32, max_iterations=3
        )
        self.assertNotIn("batch_size", payload["hyperparams"])
        self.assertEqual(payload["hyperparams"]["lora_r"], 16)
        self.assertEqual(payload["hyperparams"]["lora_alpha"], 32)
        self.assertEqual(payload["max_iterations"], 3)

        for bad_kwargs in (
            {"lora_r": 16, "lora_alpha": 24},
            {"lora_r": 12, "lora_alpha": 24},
            {"lora_r": 128, "lora_alpha": 128},
            {"max_iterations": 0},
            {"max_iterations": 6},
        ):
            with self.assertRaises(ValueError):
                build_autoscientist_payload("ds_123", **bad_kwargs)


if __name__ == "__main__":
    unittest.main()
