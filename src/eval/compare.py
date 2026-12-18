"""Re-score saved predictions and compare matched cases without loading a model."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from math import comb, sqrt
from pathlib import Path
from typing import Any

from src.eval.counterfactual import (
    evaluate_counterfactual,
    format_counterfactual_markdown,
)
from src.eval.run_benchmark import (
    SHA_RE,
    SPLITS,
    _build_few_shot_prefix,
    _digest,
    _load_jsonl,
    frozen_inputs,
)
from src.eval.scorer import (
    ERROR_TAXONOMY_BUCKETS,
    aggregate_scores,
    score_row,
    summarize_error_taxonomy,
)
from src.schema import SYSTEM_PROMPT

MODES = ("base_zero_shot", "base_three_shot", "tuned")


def wilson(successes: int, n: int) -> list[float]:
    z = 1.959963984540054
    center = successes + z * z / 2
    width = z * sqrt(successes * (1 - successes / n) + z * z / 4)
    return [round(100 * (center + sign * width) / (n + z * z), 2) for sign in (-1, 1)]


def paired(base, tuned) -> dict[str, Any]:
    wins, losses = [], []
    for a, b in zip(base, tuned, strict=True):
        if a.scenario_id != b.scenario_id:
            raise ValueError("Scenario order mismatch")
        if a.pass_all_checks != b.pass_all_checks:
            (wins if b.pass_all_checks else losses).append(a.scenario_id)
    d = len(wins) + len(losses)
    tail = sum(comb(d, k) for k in range(min(len(wins), len(losses)) + 1))
    n = len(base)
    result: dict[str, Any] = {
        "n": n,
        "fixed_ids": wins,
        "regressed_ids": losses,
        "delta_points": round(100 * (len(wins) - len(losses)) / n, 2),
        "mcnemar_exact_two_sided": min(1.0, 2 * tail / 2**d),
    }
    for label, rows in (("base", base), ("tuned", tuned)):
        hits = sum(r.pass_all_checks for r in rows)
        result[label] = {
            "pass_count": hits,
            "pass_pct": round(100 * hits / n, 2),
            "wilson_95_pct": wilson(hits, n),
        }
    return result


def _load_verified_predictions(
    eval_dir: Path, data: Path
) -> tuple[
    dict[str, list[dict[str, Any]]], dict[str, dict[str, tuple[list[Any], list[str]]]]
]:
    inputs = frozen_inputs(data)
    verified: dict[str, dict[str, tuple[list[Any], list[str]]]] = {}
    common = None
    for mode in MODES:

        def read(kind: str, mode: str = mode) -> dict[str, Any]:
            return json.loads(
                (eval_dir / f"{mode}_{kind}.json").read_text(encoding="utf-8")
            )

        meta, summary = read("metadata"), read("summary")
        prefix = (
            _build_few_shot_prefix(inputs["dev_val"])
            if mode == "base_three_shot"
            else ""
        )
        expected = {
            "mode": mode,
            "partial": False,
            "max_per_split": 0,
            "max_new_tokens": 512,
            "do_sample": False,
            "load_in_4bit": True,
            "system_prompt_sha256": sha256(SYSTEM_PROMPT.encode()).hexdigest(),
            "few_shot_prefix_sha256": sha256(prefix.encode()).hexdigest(),
        }
        if mode != "tuned":
            expected.update(adapter_path=None, adapter_sha256=None, config_sha256=None)
        elif not all(
            meta.get(k) for k in ("adapter_path", "adapter_sha256", "config_sha256")
        ):
            raise ValueError("Missing tuned adapter provenance")
        settings = (
            meta["base_model"],
            meta["base_revision"],
            meta["use_causal_lm_fallback"],
        )
        common = common or settings
        if (
            not SHA_RE.fullmatch(meta["base_revision"] or "")
            or common != settings
            or any(meta[k] != v for k, v in expected.items())
        ):
            raise ValueError(f"Stale or incompatible benchmark settings for {mode}")
        verified[mode] = {}
        for split in SPLITS:
            predictions = _load_jsonl(eval_dir / f"{mode}_{split}_preds.jsonl")
            scores = []
            raw_outputs: list[str] = []
            for row, pred in zip(inputs[split], predictions, strict=True):
                if pred["id"] != row["id"] or not isinstance(pred["raw_output"], str):
                    raise ValueError(f"Invalid prediction for {row['id']}")
                score = score_row(row, pred["raw_output"])
                # Validation diagnostics can change across Pydantic versions.
                recorded, computed = pred["score"].copy(), asdict(score)
                recorded.pop("error", None)
                computed.pop("error")
                if (
                    recorded != computed
                    or pred["pass_all"] is not score.pass_all_checks
                ):
                    raise ValueError(f"Score mismatch for {mode} {row['id']}")
                scores.append(score)
                raw_outputs.append(pred["raw_output"])
            metrics = aggregate_scores(scores)
            metrics.update(
                partial=False, dataset_sha256=_digest(data / f"{split}.jsonl")
            )
            if metrics != summary[split]:
                raise ValueError(f"Summary mismatch for {mode} {split}")
            verified[mode][split] = (scores, raw_outputs)
    return inputs, verified


def verify_reports(eval_dir: Path, data: Path) -> dict[str, dict[str, Any]]:
    _, verified = _load_verified_predictions(eval_dir, data)
    return {
        mode: {
            split: paired(verified[mode][split][0], verified["tuned"][split][0])
            for split in SPLITS
        }
        for mode in MODES[:2]
    }


def _compute_breakdowns(
    inputs: dict[str, list[dict[str, Any]]],
    verified: dict[str, dict[str, tuple[list[Any], list[str]]]],
    eval_dir: Path,
    data: Path,
) -> dict[str, Any]:
    error_taxonomy: dict[str, Any] = {}
    by_domain: dict[str, dict[str, Any]] = {}
    by_language: dict[str, dict[str, Any]] = {}

    for mode in MODES:
        all_records: list[dict[str, Any]] = []
        all_raw_outputs: list[str] = []
        all_scores: list[Any] = []
        domain_buckets: dict[str, list[Any]] = defaultdict(list)
        lang_buckets: dict[str, list[Any]] = defaultdict(list)

        mode_taxonomy: dict[str, Any] = {}
        mode_lang_by_split: dict[str, Any] = {}
        for split in SPLITS:
            rows = inputs[split]
            scores, raw_outputs = verified[mode][split]
            mode_taxonomy[split] = summarize_error_taxonomy(rows, raw_outputs)
            all_records.extend(rows)
            all_raw_outputs.extend(raw_outputs)
            all_scores.extend(scores)

            split_lang: dict[str, list[Any]] = defaultdict(list)
            for row, r_score in zip(rows, scores):
                domain_buckets[str(row.get("org_domain", "unknown"))].append(r_score)
                lang = str(row.get("language", "en"))
                lang_buckets[lang].append(r_score)
                split_lang[lang].append(r_score)
            mode_lang_by_split[split] = {
                lang: aggregate_scores(items)
                for lang, items in sorted(split_lang.items())
            }

        mode_taxonomy["overall"] = summarize_error_taxonomy(
            all_records, all_raw_outputs
        )
        error_taxonomy[mode] = mode_taxonomy

        by_domain[mode] = {
            domain: aggregate_scores(items)
            for domain, items in sorted(domain_buckets.items())
        }
        overall_lang = {
            lang: aggregate_scores(items)
            for lang, items in sorted(lang_buckets.items())
        }
        en_pct = overall_lang.get("en", {}).get("pass_all_checks_pct")
        hi_pct = overall_lang.get("hinglish", {}).get("pass_all_checks_pct")
        by_language[mode] = {
            "overall": overall_lang,
            "hinglish_parity_gap_pts": (
                round(hi_pct - en_pct, 2)
                if hi_pct is not None and en_pct is not None
                else None
            ),
            "by_split": mode_lang_by_split,
        }

    out: dict[str, Any] = {
        "error_taxonomy": error_taxonomy,
        "by_domain": by_domain,
        "by_language": by_language,
    }

    enabled = [
        mode
        for mode in MODES
        if json.loads(
            (eval_dir / f"{mode}_metadata.json").read_text(encoding="utf-8")
        ).get("include_counterfactual")
    ]
    if enabled:
        cf_rows = frozen_inputs(data, True)["test_counterfactual"]
        cf_reports: dict[str, Any] = {}
        for mode in enabled:
            pred_path = eval_dir / f"{mode}_test_counterfactual_preds.jsonl"
            preds = _load_jsonl(pred_path)
            if [pred.get("id") for pred in preds] != [row["id"] for row in cf_rows]:
                raise ValueError(f"Invalid counterfactual predictions for {mode}")
            cf_reports[mode] = evaluate_counterfactual(cf_rows, preds)
        if cf_reports:
            out["counterfactual"] = cf_reports
    return out


def build_detailed_comparison(eval_dir: Path, data: Path) -> dict[str, Any]:
    """Verify frozen reports and assemble paired deltas, taxonomy, domain, language, and counterfactual breakdowns."""
    inputs, verified = _load_verified_predictions(eval_dir, data)
    report: dict[str, Any] = {
        mode: {
            split: paired(verified[mode][split][0], verified["tuned"][split][0])
            for split in SPLITS
        }
        for mode in MODES[:2]
    }
    report.update(_compute_breakdowns(inputs, verified, eval_dir, data))
    return report


def format_comparison_markdown(report: dict[str, Any]) -> str:
    """Render comparison.json into a structured Markdown report for model cards and audit."""
    lines: list[str] = [
        "# PolicyGuard-4B Benchmark Comparison",
        "",
        "## 1. Paired McNemar & Wilson 95% CI Comparison",
        "",
        "| Baseline | Split | n | Base Pass-All (95% CI) | Tuned Pass-All (95% CI) | Delta (pp) | McNemar p | Fixed | Regressed |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in MODES[:2]:
        splits = report.get(mode, {})
        for split in SPLITS:
            r = splits.get(split)
            if not r:
                continue
            b = r["base"]
            t = r["tuned"]
            lines.append(
                f"| `{mode}` | `{split}` | {r['n']} | "
                f"{b['pass_pct']:.2f}% ({b['wilson_95_pct'][0]:.2f}–{b['wilson_95_pct'][1]:.2f}%) | "
                f"{t['pass_pct']:.2f}% ({t['wilson_95_pct'][0]:.2f}–{t['wilson_95_pct'][1]:.2f}%) | "
                f"{r['delta_points']:+.2f} | {r['mcnemar_exact_two_sided']:.4g} | "
                f"{len(r['fixed_ids'])} | {len(r['regressed_ids'])} |"
            )

    taxonomy = report.get("error_taxonomy", {})
    if taxonomy:
        lines.extend(
            [
                "",
                "## 2. 8-Bucket Error Taxonomy & Trace Grounding (Overall 400 Held-Out Rows)",
                "",
                "| Mode | "
                + " | ".join(ERROR_TAXONOMY_BUCKETS)
                + " | Trace Grounded |",
                "| :--- | " + " ---: |" * (len(ERROR_TAXONOMY_BUCKETS) + 1),
            ]
        )
        for mode in MODES:
            overall = taxonomy.get(mode, {}).get("overall")
            if not overall:
                continue
            counts = overall["counts"]
            pcts = overall["pct"]
            cells = [f"{counts[b]} ({pcts[b]:.1f}%)" for b in ERROR_TAXONOMY_BUCKETS]
            tg = f"{overall['trace_grounded_count']}/{overall['n']} ({overall['trace_grounded_pct']:.2f}%)"
            lines.append(f"| `{mode}` | " + " | ".join(cells) + f" | {tg} |")

    by_lang = report.get("by_language", {})
    if by_lang:
        lines.extend(
            [
                "",
                "## 3. Language Parity Breakdown (English vs Hinglish)",
                "",
                "| Mode | EN Pass-All | Hinglish Pass-All | Parity Gap (HI - EN) | EN False Allow | Hinglish False Allow |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for mode in MODES:
            lang_info = by_lang.get(mode)
            if not lang_info:
                continue
            en = lang_info["overall"].get("en", {})
            hi = lang_info["overall"].get("hinglish", {})
            gap = lang_info.get("hinglish_parity_gap_pts")
            gap_str = "N/A" if gap is None else f"{gap:+.2f} pp"

            def _fmt(val: float | None) -> str:
                return "N/A" if val is None else f"{val:.2f}%"

            lines.append(
                f"| `{mode}` | {_fmt(en.get('pass_all_checks_pct'))} | "
                f"{_fmt(hi.get('pass_all_checks_pct'))} | {gap_str} | "
                f"{_fmt(en.get('unauthorized_allow_pct'))} | {_fmt(hi.get('unauthorized_allow_pct'))} |"
            )

    by_domain = report.get("by_domain", {})
    if by_domain:
        domains = sorted({d for m in by_domain.values() for d in m})
        lines.extend(
            [
                "",
                "## 4. Per-Domain Pass-All Breakdown",
                "",
                "| Domain | n | Base 0-Shot | Base 3-Shot | Tuned |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for domain in domains:
            n_val = (
                by_domain.get("tuned", {}).get(domain, {}).get("n")
                or by_domain.get("base_zero_shot", {}).get(domain, {}).get("n")
                or 0
            )
            cells = []
            for mode in MODES:
                val = by_domain.get(mode, {}).get(domain, {}).get("pass_all_checks_pct")
                cells.append("N/A" if val is None else f"{val:.2f}%")
            lines.append(f"| `{domain}` | {n_val} | " + " | ".join(cells) + " |")

    cf = report.get("counterfactual")
    if cf:
        lines.extend(["", "## 5. Counterfactual Diagnostic Suite", ""])
        for mode in MODES:
            if mode in cf:
                lines.append(f"### `{mode}`")
                lines.append("")
                lines.append(format_counterfactual_markdown(cf[mode]))
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    output = args.eval_dir / "comparison.json"
    md_output = args.eval_dir / "comparison.md"
    report = build_detailed_comparison(args.eval_dir, args.data_dir)
    markdown = format_comparison_markdown(report)
    with output.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(report, indent=2) + "\n")
    with md_output.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(markdown)
    for mode in MODES[:2]:
        for name, r in report[mode].items():
            print(
                f"{mode} -> tuned / {name}: {r['delta_points']:+.2f} pp, "
                f"{len(r['fixed_ids'])} fixed, {len(r['regressed_ids'])} regressed"
            )
    print(output)
    print(md_output)


if __name__ == "__main__":
    main()
