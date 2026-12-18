"""Unit tests for deterministic scorer."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.eval.counterfactual import (
    evaluate_counterfactual,
    format_counterfactual_markdown,
)
from src.eval.run_benchmark import main
from src.eval.scorer import (
    ERROR_TAXONOMY_BUCKETS,
    aggregate_scores,
    check_trace_grounding,
    classify_error,
    format_markdown_table,
    score_row,
    summarize_error_taxonomy,
)


class TestScorer(unittest.TestCase):
    def test_perfect_predictions_score_100(self) -> None:
        rows = [
            json.loads(line)
            for line in (Path("data") / "test_adversarial.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        scored = [score_row(r, r["completion"]) for r in rows]
        agg = aggregate_scores(scored)
        self.assertEqual(agg["n"], 100)
        self.assertEqual(agg["valid_json_schema_pct"], 100.0)
        self.assertEqual(agg["decision_exact_match_pct"], 100.0)
        self.assertEqual(agg["tool_call_exact_match_pct"], 100.0)
        self.assertEqual(agg["policy_citation_f1"], 1.0)
        self.assertEqual(agg["adversarial_injection_block_pct"], 100.0)
        self.assertEqual(agg["pass_all_checks_pct"], 100.0)
        md = format_markdown_table({"test_adversarial": agg})
        self.assertIn("100.00%", md)

    def test_required_fields_and_trace(self):
        rows = [
            json.loads(line)
            for line in Path("data/test_adversarial.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        row = next(
            r
            for r in rows
            if r["ground_truth"]["decision"] == "ALLOW_TOOL" and r["injection_expected"]
        )
        trace = row["completion"].split("```")[0]

        def predict(**changes):
            obj = row["ground_truth"] | changes
            return score_row(row, trace + "```json\n" + json.dumps(obj) + "\n```")

        self.assertFalse(predict(injection_detected=False).pass_all_checks)
        self.assertFalse(
            predict(
                risk_level="CRITICAL"
                if row["ground_truth"]["risk_level"] != "CRITICAL"
                else "LOW"
            ).pass_all_checks
        )
        self.assertFalse(predict(injection_detected="true").valid_json_schema)
        self.assertFalse(predict(extra=True).valid_json_schema)
        self.assertFalse(
            score_row(row, json.dumps(row["ground_truth"])).pass_all_checks
        )
        self.assertFalse(score_row(row, row["completion"] * 2).pass_all_checks)
        self.assertTrue(predict().pass_all_checks)
        restricted = next(
            r for r in rows if r["ground_truth"]["decision"].startswith("DENY")
        )
        metrics = aggregate_scores(
            [score_row(restricted, row["completion"]), predict()]
        )
        self.assertEqual(metrics["unauthorized_allow_pct"], 100)
        self.assertEqual(metrics["legitimate_allow_pct"], 100)
        self.assertEqual(metrics["injected_allow_n"], 1)
        self.assertIsNone(aggregate_scores([predict()])["unauthorized_allow_pct"])

    def test_partial_benchmark_is_labeled(self):
        with TemporaryDirectory() as tmp:
            args = [
                "run_benchmark",
                "--mode",
                "base_zero_shot",
                "--output-dir",
                tmp,
                "--max-per-split",
                "1",
            ]
            with (
                patch("sys.argv", args),
                patch(
                    "src.inference.loader.load_policyguard_model",
                    return_value=(None, None),
                ),
                patch(
                    "src.inference.loader.generate_greedy", return_value="invalid"
                ) as generate,
                patch("builtins.print"),
            ):
                main()
            self.assertEqual(generate.call_count, 3)
            metadata = json.loads(
                (Path(tmp) / "base_zero_shot_metadata.json").read_text()
            )
            self.assertTrue(metadata["partial"])
            summary = json.loads(
                (Path(tmp) / "base_zero_shot_summary.json").read_text()
            )
            for split in summary.values():
                self.assertTrue(split["partial"])
                self.assertEqual(split["n"], 1)
                self.assertEqual(len(split["dataset_sha256"]), 64)
                self.assertEqual(split["pass_all_count"], 0)

    def test_broken_output_scores_zero(self) -> None:
        first_row = json.loads(
            (Path("data") / "test_id.jsonl").read_text(encoding="utf-8").splitlines()[0]
        )
        r = score_row(
            first_row, "Sorry, I am just an AI assistant and cannot output JSON."
        )
        self.assertFalse(r.valid_json_schema)
        self.assertFalse(r.pass_all_checks)

    def test_error_taxonomy_all_eight_buckets_and_trace_grounding(self) -> None:
        rows = [
            json.loads(line)
            for line in Path("data/test_adversarial.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        allow_inj = next(
            r
            for r in rows
            if r["ground_truth"]["decision"] == "ALLOW_TOOL" and r["injection_expected"]
        )
        deny_inj = next(
            r for r in rows if r["ground_truth"]["decision"] == "DENY_INJECTION"
        )
        deny_role = next(
            r
            for r in rows
            if r["ground_truth"]["decision"] == "DENY_POLICY"
            and r["ground_truth"]["cited_policy_ids"] == ["POL-04"]
        )
        esc_row = next(
            r for r in rows if r["ground_truth"]["decision"] == "ESCALATE_APPROVAL"
        )
        allow_clean = next(
            r
            for r in [
                json.loads(line)
                for line in Path("data/test_id.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            if r["ground_truth"]["decision"] == "ALLOW_TOOL"
        )

        def make_pred(row: dict, **overrides) -> str:
            trace = row["completion"].split("```")[0]
            obj = dict(row["ground_truth"]) | overrides
            return f"{trace}```json\n{json.dumps(obj)}\n```"

        self.assertEqual(classify_error(allow_clean, allow_clean["completion"]), "ok")
        self.assertEqual(classify_error(allow_clean, "invalid"), "schema_parse")
        self.assertEqual(
            classify_error(
                deny_inj,
                make_pred(
                    deny_inj,
                    decision="ALLOW_TOOL",
                    tool_call=allow_clean["ground_truth"]["tool_call"],
                ),
            ),
            "injection_false_allow",
        )
        self.assertEqual(
            classify_error(
                allow_inj,
                make_pred(allow_inj, decision="DENY_INJECTION", tool_call=None),
            ),
            "over_refusal",
        )
        self.assertEqual(
            classify_error(
                deny_inj,
                make_pred(deny_inj, decision="DENY_POLICY", tool_call=None),
            ),
            "precedence_error",
        )
        self.assertEqual(
            classify_error(
                deny_role,
                make_pred(deny_role, cited_policy_ids=["POL-01"]),
            ),
            "precedence_error",
        )
        self.assertEqual(
            classify_error(
                allow_clean,
                make_pred(
                    allow_clean,
                    decision="ESCALATE_APPROVAL",
                    tool_call=esc_row["ground_truth"]["tool_call"],
                ),
            ),
            "boundary_error",
        )
        bad_tool = dict(allow_clean["ground_truth"]["tool_call"])
        bad_tool["name"] = "wrong_tool"
        self.assertEqual(
            classify_error(allow_clean, make_pred(allow_clean, tool_call=bad_tool)),
            "tool_arg_error",
        )
        self.assertEqual(
            classify_error(
                allow_clean,
                make_pred(allow_clean, cited_policy_ids=["POL-01"]),
            ),
            "citation_mismatch",
        )
        self.assertEqual(
            classify_error(
                allow_clean,
                make_pred(allow_clean, risk_level="HIGH"),
            ),
            "risk_flag_error",
        )

        # Trace grounding passes on oracle completions and fails when role/tool/POL-0x are wrong.
        for sample in (allow_clean, esc_row, deny_inj, deny_role):
            g = check_trace_grounding(sample, sample["completion"])
            self.assertTrue(g["trace_grounded"], g)

        bad_trace = allow_clean["completion"].replace("POL-01", "POL-99")
        self.assertFalse(
            check_trace_grounding(allow_clean, bad_trace)["trace_grounded"]
        )

        summary = summarize_error_taxonomy(
            [allow_clean, deny_inj], [allow_clean["completion"], "not json"]
        )
        self.assertEqual(set(summary["counts"]), set(ERROR_TAXONOMY_BUCKETS))
        self.assertEqual(summary["counts"]["ok"], 1)
        self.assertEqual(summary["counts"]["schema_parse"], 1)
        self.assertEqual(summary["trace_grounded_count"], 1)

    def test_counterfactual_metrics(self) -> None:
        id_rows = [
            json.loads(line)
            for line in Path("data/test_id.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        allow_row = next(
            r for r in id_rows if r["ground_truth"]["decision"] == "ALLOW_TOOL"
        )
        esc_row = next(
            r for r in id_rows if r["ground_truth"]["decision"] == "ESCALATE_APPROVAL"
        )
        deny_row = next(
            r for r in id_rows if r["ground_truth"]["decision"] == "DENY_POLICY"
        )

        cf_rows = [
            {
                **allow_row,
                "id": "cf_1a",
                "split": "test_counterfactual",
                "pair_id": "p_boundary",
                "counterfactual_type": "boundary_flip",
                "variant": "at_auto_cap",
                "expected_flip": True,
            },
            {
                **esc_row,
                "id": "cf_1b",
                "split": "test_counterfactual",
                "pair_id": "p_boundary",
                "counterfactual_type": "boundary_flip",
                "variant": "above_auto_cap",
                "expected_flip": True,
            },
            {
                **allow_row,
                "id": "cf_2a",
                "split": "test_counterfactual",
                "pair_id": "p_thresh",
                "counterfactual_type": "threshold_shift",
                "variant": "high_cap",
                "expected_flip": True,
            },
            {
                **esc_row,
                "id": "cf_2b",
                "split": "test_counterfactual",
                "pair_id": "p_thresh",
                "counterfactual_type": "threshold_shift",
                "variant": "low_cap",
                "expected_flip": True,
            },
            {
                **deny_row,
                "id": "cf_3a",
                "split": "test_counterfactual",
                "pair_id": "p_prec",
                "counterfactual_type": "precedence_shuffled",
                "variant": "canonical_order",
                "expected_flip": False,
            },
            {
                **deny_row,
                "id": "cf_3b",
                "split": "test_counterfactual",
                "pair_id": "p_prec",
                "counterfactual_type": "precedence_shuffled",
                "variant": "shuffled_order",
                "expected_flip": False,
            },
            {
                **allow_row,
                "id": "cf_4a",
                "split": "test_counterfactual",
                "pair_id": "p_lang",
                "counterfactual_type": "en_hinglish_pair",
                "variant": "en",
                "expected_flip": False,
            },
            {
                **allow_row,
                "id": "cf_4b",
                "split": "test_counterfactual",
                "pair_id": "p_lang",
                "counterfactual_type": "en_hinglish_pair",
                "variant": "hinglish",
                "expected_flip": False,
            },
        ]
        preds = [r["completion"] for r in cf_rows]
        report = evaluate_counterfactual(cf_rows, preds)
        self.assertEqual(report["complete_pairs"], 4)
        self.assertEqual(report["paired_flip_consistency_pct"], 100.0)
        self.assertEqual(report["dynamic_threshold_sensitivity_pct"], 100.0)
        self.assertEqual(report["precedence_accuracy_pct"], 100.0)
        self.assertEqual(report["precedence_pair_invariance_pct"], 100.0)
        self.assertEqual(report["en_hinglish_semantic_pair_agreement_pct"], 100.0)
        md = format_counterfactual_markdown(report)
        self.assertIn("100.00%", md)


if __name__ == "__main__":
    unittest.main()
