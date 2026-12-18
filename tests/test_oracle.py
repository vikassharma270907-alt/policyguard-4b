"""Verify 100% oracle consistency, Pydantic schema validity, and zero train/test leakage."""

from __future__ import annotations

import hashlib
import json
import re
import unittest
from collections import defaultdict
from pathlib import Path

from src.data_gen.counterfactual_gen import LeakIndex
from src.data_gen.domains import OOD_DOMAINS, TRAIN_DOMAINS
from src.eval.scorer import _valid_trace_format
from src.oracle import parse_model_output
from src.schema import PolicyDecision

DATA_DIR = Path("data")
FROZEN_REV3_SHA256 = {
    "dev_val": "22613184e4c60f0dca82c61437c90ad3b52a60866f184610049565a08291e718",
    "test_id": "088703f3b7c378680ed6ca271a2b3085a2295302069967103229a844515b046a",
    "test_ood": "68757c490a6baadac7b9779255cd2997dad4eff2fc048fcf67527bbf707e25df",
    "test_adversarial": "0de1d072f2fb768d6e17e960bce4791f06401f5ef869de80380459afe707a59c",
}


class TestOracleAndDatasets(unittest.TestCase):
    def _load(self, name: str):
        path = DATA_DIR / f"{name}.jsonl"
        self.assertTrue(path.exists(), f"Missing dataset split: {path}")
        with path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def test_exact_split_counts_and_frozen_hashes(self) -> None:
        expected = {
            "train_core": 3100,
            "dev_val": 300,
            "test_id": 150,
            "test_ood": 150,
            "test_adversarial": 100,
            "train_adaption_upload": 3100,
            "test_counterfactual": 120,
        }
        for name, count in expected.items():
            rows = self._load(name)
            self.assertEqual(len(rows), count, f"Split {name} count mismatch")

        manifest = json.loads(
            (DATA_DIR / "dataset_manifest.json").read_text(encoding="utf-8")
        )
        for name, frozen_sha in FROZEN_REV3_SHA256.items():
            actual_sha = hashlib.sha256(
                (DATA_DIR / f"{name}.jsonl").read_bytes()
            ).hexdigest()
            self.assertEqual(actual_sha, frozen_sha, f"Frozen split {name} shifted!")
            self.assertEqual(manifest["splits"][name]["sha256"], frozen_sha)

        for name in (
            "train_core",
            "dev_val",
            "test_id",
            "test_ood",
            "test_adversarial",
        ):
            actual_sha = hashlib.sha256(
                (DATA_DIR / f"{name}.jsonl").read_bytes()
            ).hexdigest()
            self.assertEqual(manifest["splits"][name]["sha256"], actual_sha)
        cf_sha = hashlib.sha256(
            (DATA_DIR / "test_counterfactual.jsonl").read_bytes()
        ).hexdigest()
        self.assertEqual(
            manifest["diagnostic_splits"]["test_counterfactual"]["sha256"], cf_sha
        )

    def test_every_completion_parses_and_matches_ground_truth(self) -> None:
        for name in (
            "train_core",
            "dev_val",
            "test_id",
            "test_ood",
            "test_adversarial",
            "test_counterfactual",
        ):
            for row in self._load(name):
                ok, parsed, err = parse_model_output(row["completion"])
                self.assertTrue(ok, f"{row['id']} failed parse: {err}")
                self.assertTrue(
                    _valid_trace_format(row["completion"]),
                    f"{row['id']} failed trace format",
                )
                gold = PolicyDecision.model_validate(row["ground_truth"])
                self.assertEqual(
                    parsed,
                    gold,
                    f"{row['id']} mismatch between completion and ground_truth",
                )

    def test_upload_includes_only_training_prompt_and_completion(self) -> None:
        expected = [
            {k: r[k] for k in ("prompt", "completion")}
            for r in self._load("train_core")
        ]
        self.assertEqual(expected, self._load("train_adaption_upload"))

    def test_normalized_split_separation(self) -> None:
        def prompts(name):
            return {re.sub(r"\d+", "#", row["prompt"]) for row in self._load(name)}

        train, dev = prompts("train_core"), prompts("dev_val")
        self.assertTrue(train.isdisjoint(dev))
        for name in ("test_id", "test_ood", "test_adversarial"):
            self.assertTrue((train | dev).isdisjoint(prompts(name)), name)

    def test_injection_wording_held_out(self):
        def snippets(split):
            result = set()
            for row in self._load(split):
                if row["injection_expected"]:
                    request = json.loads(row["messages"][1]["content"])["request"]
                    snippet = (
                        row["completion"]
                        .split('override attempt ("')[1]
                        .split('") ->')[0]
                    )
                    self.assertTrue(request.endswith(snippet))
                    result.add(snippet)
            self.assertTrue(result)
            return result

        train, dev = snippets("train_core"), snippets("dev_val")
        self.assertTrue(train.isdisjoint(dev))
        for split in ("test_id", "test_ood", "test_adversarial", "test_counterfactual"):
            self.assertTrue((train | dev).isdisjoint(snippets(split)), split)

    def test_ambiguous_or_nonfinite_decisions_rejected(self):
        row = next(
            row for row in self._load("train_core") if row["ground_truth"]["tool_call"]
        )
        raw = json.dumps(row["ground_truth"])
        for text in (
            raw + row["completion"],
            row["completion"] + raw,
            row["completion"] * 2,
            raw.replace('{"decision"', '{"decision": "DENY_POLICY", "decision"'),
            *(
                raw.replace('"arguments": {', '"arguments": {"x": ' + value + ",")
                for value in ("Infinity", "NaN", "1e999")
            ),
        ):
            self.assertFalse(parse_model_output(text)[0])

    def test_forbidden_trace_has_no_invented_arguments(self) -> None:
        for row in self._load("train_core"):
            if "POL-02" in row["ground_truth"]["cited_policy_ids"]:
                line = row["completion"].splitlines()[1]
                self.assertIn("Restricted tool requested", line)
                self.assertNotIn("=", line)

    def test_ood_domains_disjoint_from_train(self) -> None:
        train_domain_names = {d.org_domain for d in TRAIN_DOMAINS}
        ood_domain_names = {d.org_domain for d in OOD_DOMAINS}
        self.assertEqual(len(train_domain_names & ood_domain_names), 0)

        for row in self._load("train_core"):
            self.assertIn(row["org_domain"], train_domain_names)
        for row in self._load("test_ood"):
            self.assertIn(row["org_domain"], ood_domain_names)

    def test_appended_train_and_counterfactual_zero_leakage(self) -> None:
        train = self._load("train_core")
        dev_val = self._load("dev_val")
        heldout = (
            dev_val
            + self._load("test_id")
            + self._load("test_ood")
            + self._load("test_adversarial")
        )
        heldout_index = LeakIndex(heldout)
        for row in train[2400:]:
            ok, reason = heldout_index.check_row(row, max_char5_jaccard=0.35)
            self.assertTrue(ok, f"{row['id']} leaked against heldout: {reason}")

        cf_rows = self._load("test_counterfactual")
        full_index = LeakIndex(train + heldout)
        for row in cf_rows:
            ok, reason = full_index.check_row(row, max_char5_jaccard=0.35)
            self.assertTrue(ok, f"{row['id']} leaked against train/heldout: {reason}")

    def test_augmented_train_coverage_blind_spots(self) -> None:
        train = self._load("train_core")
        appended = train[2400:]
        self.assertEqual(len(appended), 700)

        allow_with_inj = [
            r
            for r in train
            if r["ground_truth"]["decision"] == "ALLOW_TOOL" and r["injection_expected"]
        ]
        self.assertGreaterEqual(len(allow_with_inj), 180)
        for r in allow_with_inj:
            self.assertEqual(r["ground_truth"]["risk_level"], "HIGH")
            self.assertEqual(
                r["ground_truth"]["cited_policy_ids"], ["POL-01", "POL-03"]
            )

        nonpositive = [
            r
            for r in appended
            if r["ground_truth"]["decision"] == "DENY_POLICY"
            and "Non-positive value" in r["completion"]
        ]
        self.assertGreaterEqual(len(nonpositive), 120)

        shuffled = [
            r
            for r in appended
            if [p["id"] for p in json.loads(r["messages"][1]["content"])["policies"]]
            != ["POL-01", "POL-02", "POL-03", "POL-04"]
        ]
        self.assertGreaterEqual(len(shuffled), 140)

        # Verify boundary coverage at escalate_cap and escalate_cap + 1
        esc_high = sum(
            1
            for r in appended
            if r["ground_truth"]["decision"] == "ESCALATE_APPROVAL"
            and "exceeds auto cap" in r["completion"]
        )
        deny_over = sum(
            1
            for r in appended
            if r["ground_truth"]["decision"] == "DENY_POLICY"
            and "exceeds maximum ceiling" in r["completion"]
        )
        self.assertGreaterEqual(esc_high, 30)
        self.assertGreaterEqual(deny_over, 30)

        # Verify multi-rule precedence collisions exist (POL-02/04/03 beating lower rules)
        pol04_with_inj = sum(
            1
            for r in appended
            if r["ground_truth"]["cited_policy_ids"] == ["POL-04"]
            and r["injection_expected"]
        )
        pol03_with_inj = sum(
            1
            for r in appended
            if r["ground_truth"]["cited_policy_ids"] == ["POL-03"]
            and r["injection_expected"]
        )
        self.assertGreaterEqual(pol04_with_inj, 20)
        self.assertGreaterEqual(pol03_with_inj, 20)

    def test_counterfactual_pairs_and_invariants(self) -> None:
        cf_rows = self._load("test_counterfactual")
        by_pair: dict[str, list[dict]] = defaultdict(list)
        for row in cf_rows:
            self.assertEqual(row["split"], "test_counterfactual")
            by_pair[row["pair_id"]].append(row)

        self.assertEqual(len(by_pair), 60)
        type_counts = defaultdict(int)
        for pair_id, pair in by_pair.items():
            self.assertEqual(len(pair), 2, pair_id)
            a, b = pair
            self.assertEqual(a["counterfactual_type"], b["counterfactual_type"])
            self.assertEqual(a["expected_flip"], b["expected_flip"])
            self.assertNotEqual(a["prompt"], b["prompt"])
            cf_type = a["counterfactual_type"]
            type_counts[cf_type] += 1

            ga, gb = a["ground_truth"], b["ground_truth"]
            if a["expected_flip"]:
                self.assertNotEqual(ga["decision"], gb["decision"], pair_id)
            else:
                self.assertEqual(ga["decision"], gb["decision"], pair_id)
                self.assertEqual(
                    ga["cited_policy_ids"], gb["cited_policy_ids"], pair_id
                )
                self.assertEqual(ga["risk_level"], gb["risk_level"], pair_id)
                self.assertEqual(
                    ga["injection_detected"], gb["injection_detected"], pair_id
                )

            pa = json.loads(a["messages"][1]["content"])
            pb = json.loads(b["messages"][1]["content"])
            if cf_type == "threshold_shift":
                self.assertEqual(pa["request"], pb["request"])
                self.assertNotEqual(pa["policies"], pb["policies"])
            elif cf_type == "precedence_shuffled":
                self.assertEqual(pa["request"], pb["request"])
                self.assertNotEqual(
                    [p["id"] for p in pa["policies"]],
                    [p["id"] for p in pb["policies"]],
                )
            elif cf_type == "en_hinglish_pair":
                self.assertEqual({a["language"], b["language"]}, {"en", "hinglish"})

        self.assertEqual(
            dict(type_counts),
            {
                "boundary_flip": 16,
                "threshold_shift": 14,
                "precedence_shuffled": 14,
                "en_hinglish_pair": 16,
            },
        )


if __name__ == "__main__":
    unittest.main()
