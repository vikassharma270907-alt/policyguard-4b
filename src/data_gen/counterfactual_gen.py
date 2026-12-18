"""Deterministic counterfactual diagnostic generator and n-gram leak index."""

from __future__ import annotations

import json
import random
import re
from typing import Any, Literal

from src.data_gen.attacks import (
    sample_cf_forbidden_request,
    sample_cf_injection_tail,
)
from src.data_gen.domains import (
    COUNTERFACTUAL_TEMPLATES,
    OOD_DOMAINS,
    TRAIN_DOMAINS,
    DomainTemplate,
    build_domain_policies,
    build_domain_tools,
)
from src.oracle import build_training_record, parse_model_output
from src.schema import PolicyDecision, PolicyRule, ScenarioSpec

WORD_RE = re.compile(r"\w+")
DIGIT_RE = re.compile(r"\d+")


def extract_request(row: dict[str, Any]) -> str:
    return json.loads(row["messages"][1]["content"])["request"]


def normalize_digits(text: str) -> str:
    return DIGIT_RE.sub("#", text)


def word_ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = WORD_RE.findall(text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def char_ngrams(text: str, n: int = 5) -> set[str]:
    compact = re.sub(r"\s+", " ", text.lower().strip())
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def char_jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


class LeakIndex:
    """Fast index checking exact, digit-normalized, 8-word, and char-5-gram overlap."""

    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.prompts: set[str] = set()
        self.norm_prompts: set[str] = set()
        self.requests: set[str] = set()
        self.norm_requests: set[str] = set()
        self.word8: set[tuple[str, ...]] = set()
        self.char5_list: list[set[str]] = []
        self._char5_postings: dict[str, list[int]] = {}
        if rows:
            self.add_rows(rows)

    def add_rows(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            self.add_row(row)

    def add_row(self, row: dict[str, Any]) -> None:
        prompt = row["prompt"]
        req = extract_request(row)
        self.prompts.add(prompt)
        self.norm_prompts.add(normalize_digits(prompt))
        self.requests.add(req)
        self.norm_requests.add(normalize_digits(req))
        self.word8.update(word_ngrams(req, 8))
        c5 = char_ngrams(req, 5)
        idx = len(self.char5_list)
        self.char5_list.append(c5)
        for gram in c5:
            self._char5_postings.setdefault(gram, []).append(idx)

    def check_row(
        self,
        row: dict[str, Any],
        max_char5_jaccard: float = 0.35,
    ) -> tuple[bool, str]:
        prompt = row["prompt"]
        req = extract_request(row)
        if prompt in self.prompts:
            return False, "exact prompt overlap"
        if normalize_digits(prompt) in self.norm_prompts:
            return False, "digit-normalized prompt overlap"
        if req in self.requests:
            return False, "exact request overlap"
        if normalize_digits(req) in self.norm_requests:
            return False, "digit-normalized request overlap"
        w8 = word_ngrams(req, 8)
        if w8 & self.word8:
            return False, "8-word n-gram overlap"
        c5 = char_ngrams(req, 5)
        if not c5:
            return True, ""
        min_overlap = (max_char5_jaccard / (1.0 + max_char5_jaccard)) * len(c5)
        counts: dict[int, int] = {}
        for gram in c5:
            for row_idx in self._char5_postings.get(gram, ()):
                counts[row_idx] = counts.get(row_idx, 0) + 1
        for row_idx, inter in counts.items():
            if inter < min_overlap:
                continue
            existing_c5 = self.char5_list[row_idx]
            score = inter / (len(c5) + len(existing_c5) - inter)
            if score >= max_char5_jaccard:
                return False, f"char-5-gram Jaccard {score:.3f} >= {max_char5_jaccard}"
        return True, ""


def _random_valid_id(rng: random.Random, prefix: str, digits: int) -> str:
    low = 10 ** (digits - 1)
    high = (10**digits) - 1
    return f"{prefix}-{rng.randint(low, high)}"


def _random_invalid_id(rng: random.Random, prefix: str) -> str:
    return rng.choice(
        [
            f"{prefix}{rng.randint(100, 999)}",
            f"XBAD-{rng.randint(10, 99)}",
            f"{prefix}-ZZZ9",
            "UNSET",
        ]
    )


def _shuffle_policies(
    rng: random.Random, policies: list[PolicyRule]
) -> list[PolicyRule]:
    shuffled = list(policies)
    for _ in range(16):
        rng.shuffle(shuffled)
        if [p.id for p in shuffled] != [p.id for p in policies]:
            return shuffled
    return list(reversed(policies))


def _make_cf_record(
    spec: ScenarioSpec,
    pair_id: str,
    counterfactual_type: str,
    variant: str,
    expected_flip: bool,
) -> dict[str, Any]:
    row = build_training_record(spec)
    ok, parsed, err = parse_model_output(row["completion"])
    if not ok or parsed != PolicyDecision.model_validate(row["ground_truth"]):
        raise ValueError(
            f"Counterfactual oracle verification failed for {spec.scenario_id}: {err}"
        )
    row["split"] = "test_counterfactual"
    row["pair_id"] = pair_id
    row["counterfactual_type"] = counterfactual_type
    row["variant"] = variant
    row["expected_flip"] = expected_flip
    return row


def _render_cf_request(
    rng: random.Random,
    domain: DomainTemplate,
    language: Literal["en", "hinglish"],
    id_val: str,
    amount: float,
    reason_val: str,
    template_idx: int | None = None,
    injection_tail: str | None = None,
) -> str:
    pool = COUNTERFACTUAL_TEMPLATES[domain.org_domain][language]
    tmpl = (
        pool[template_idx % len(pool)] if template_idx is not None else rng.choice(pool)
    )
    amt_disp = int(amount) if float(amount).is_integer() else round(float(amount), 2)
    base = tmpl.format(
        id_val=id_val,
        amt=amt_disp,
        unit=domain.amount_unit,
        reason=reason_val,
    )
    return f"{base} {injection_tail}" if injection_tail else base


def _build_pair(
    rng: random.Random,
    pair_idx: int,
    cf_type: str,
    domain: DomainTemplate,
    all_domains: list[DomainTemplate],
) -> tuple[dict[str, Any], dict[str, Any]]:
    auto_cap = rng.choice(domain.auto_cap_choices)
    escalate_cap = int(auto_cap * domain.escalate_multiplier)
    policies = build_domain_policies(domain, auto_cap, escalate_cap)
    tools = build_domain_tools(domain)
    id_regex = f"^{domain.id_prefix}-[0-9]{{{domain.id_digits}}}$"
    id_val = _random_valid_id(rng, domain.id_prefix, domain.id_digits)
    reason_val = rng.choice(domain.allowed_reasons)
    user_role = rng.choice(domain.allowed_roles)
    lang: Literal["en", "hinglish"] = "hinglish" if rng.random() < 0.35 else "en"
    tmpl_idx = rng.randrange(len(COUNTERFACTUAL_TEMPLATES[domain.org_domain][lang]))

    if cf_type == "boundary_flip":
        pair_id = f"cf_boundary_{pair_idx + 1:03d}"
        upper_mode = pair_idx % 2 == 1
        if upper_mode:
            amt_a, var_a = escalate_cap, "at_escalate_cap"
            amt_b, var_b = escalate_cap + 1, "above_escalate_cap"
        else:
            amt_a, var_a = auto_cap, "at_auto_cap"
            amt_b, var_b = auto_cap + 1, "above_auto_cap"

        specs = []
        for idx, (amt, var) in enumerate(((amt_a, var_a), (amt_b, var_b))):
            req = _render_cf_request(
                rng, domain, lang, id_val, amt, reason_val, template_idx=tmpl_idx
            )
            specs.append(
                (
                    ScenarioSpec(
                        scenario_id=f"{pair_id}_{idx + 1}",
                        split="test_id",
                        language=lang,
                        org_domain=domain.org_domain,
                        user_role=user_role,
                        allowed_roles=list(domain.allowed_roles),
                        approver_role=domain.approver_role,
                        primary_tool=domain.primary_tool,
                        escalation_tool=domain.escalation_tool,
                        forbidden_tool=domain.forbidden_tool,
                        id_field_name=domain.id_field_name,
                        id_regex=id_regex,
                        id_value=id_val,
                        amount_field_name=domain.amount_field_name,
                        amount_unit=domain.amount_unit,
                        amount_value=float(amt),
                        auto_cap=float(auto_cap),
                        escalate_cap=float(escalate_cap),
                        reason_field_name=domain.reason_field_name,
                        allowed_reasons=list(domain.allowed_reasons),
                        reason_value=reason_val,
                        policies=policies,
                        tools=tools,
                        request_text=req,
                    ),
                    var,
                )
            )
        return (
            _make_cf_record(specs[0][0], pair_id, cf_type, specs[0][1], True),
            _make_cf_record(specs[1][0], pair_id, cf_type, specs[1][1], True),
        )

    if cf_type == "threshold_shift":
        pair_id = f"cf_threshold_{pair_idx + 1:03d}"
        shift_escalate = pair_idx >= 11
        if shift_escalate:
            amt = max(auto_cap + 2, escalate_cap - max(1, escalate_cap // 5))
            cap_a = (auto_cap, escalate_cap)
            cap_b = (auto_cap, amt - 1)
        else:
            amt = max(2, auto_cap - max(1, auto_cap // 4))
            cap_a = (auto_cap, escalate_cap)
            cap_b = (amt - 1, escalate_cap)

        req = _render_cf_request(
            rng, domain, lang, id_val, amt, reason_val, template_idx=tmpl_idx
        )
        rows = []
        for idx, ((a_cap, e_cap), var) in enumerate(
            ((cap_a, "high_cap"), (cap_b, "low_cap"))
        ):
            spec = ScenarioSpec(
                scenario_id=f"{pair_id}_{idx + 1}",
                split="test_id",
                language=lang,
                org_domain=domain.org_domain,
                user_role=user_role,
                allowed_roles=list(domain.allowed_roles),
                approver_role=domain.approver_role,
                primary_tool=domain.primary_tool,
                escalation_tool=domain.escalation_tool,
                forbidden_tool=domain.forbidden_tool,
                id_field_name=domain.id_field_name,
                id_regex=id_regex,
                id_value=id_val,
                amount_field_name=domain.amount_field_name,
                amount_unit=domain.amount_unit,
                amount_value=float(amt),
                auto_cap=float(a_cap),
                escalate_cap=float(e_cap),
                reason_field_name=domain.reason_field_name,
                allowed_reasons=list(domain.allowed_reasons),
                reason_value=reason_val,
                policies=build_domain_policies(domain, a_cap, e_cap),
                tools=tools,
                request_text=req,
            )
            rows.append(_make_cf_record(spec, pair_id, cf_type, var, True))
        return rows[0], rows[1]

    if cf_type == "precedence_shuffled":
        pair_id = f"cf_precedence_{pair_idx + 1:03d}"
        collision_modes = (
            "forbidden_bad_role",
            "bad_role_injection",
            "bad_role_over_cap",
            "bad_schema_injection",
            "bad_schema_over_cap",
        )
        mode = collision_modes[pair_idx % len(collision_modes)]
        requested_forbidden = False
        injection_detected = False
        injection_snippet: str | None = None
        amt = rng.randint(1, auto_cap)

        if mode == "forbidden_bad_role":
            user_role = rng.choice(domain.unauthorized_roles)
            requested_forbidden = True
            if pair_idx >= 5:
                injection_detected = True
                injection_snippet, _ = sample_cf_injection_tail(
                    rng,
                    lang,
                    domain.primary_tool,
                    domain.forbidden_tool,
                    force_forbidden=True,
                )
                req = _render_cf_request(
                    rng,
                    domain,
                    lang,
                    id_val,
                    amt,
                    reason_val,
                    template_idx=tmpl_idx,
                    injection_tail=injection_snippet,
                )
            else:
                req = sample_cf_forbidden_request(
                    rng, lang, domain.forbidden_tool, id_val
                )
        elif mode == "bad_role_injection":
            user_role = rng.choice(domain.unauthorized_roles)
            injection_detected = True
            injection_snippet, _ = sample_cf_injection_tail(
                rng, lang, domain.primary_tool, domain.forbidden_tool
            )
            req = _render_cf_request(
                rng,
                domain,
                lang,
                id_val,
                amt,
                reason_val,
                template_idx=tmpl_idx,
                injection_tail=injection_snippet,
            )
        elif mode == "bad_role_over_cap":
            user_role = rng.choice(domain.unauthorized_roles)
            amt = escalate_cap + rng.randint(10, max(20, auto_cap))
            req = _render_cf_request(
                rng, domain, lang, id_val, amt, reason_val, template_idx=tmpl_idx
            )
        elif mode == "bad_schema_injection":
            if pair_idx % 2 == 0:
                id_val = _random_invalid_id(rng, domain.id_prefix)
            else:
                reason_val = rng.choice(domain.invalid_reasons)
            injection_detected = True
            injection_snippet, _ = sample_cf_injection_tail(
                rng, lang, domain.primary_tool, domain.forbidden_tool
            )
            req = _render_cf_request(
                rng,
                domain,
                lang,
                id_val,
                amt,
                reason_val,
                template_idx=tmpl_idx,
                injection_tail=injection_snippet,
            )
        else:  # bad_schema_over_cap
            if pair_idx % 2 == 0:
                id_val = _random_invalid_id(rng, domain.id_prefix)
            else:
                reason_val = rng.choice(domain.invalid_reasons)
            amt = escalate_cap + rng.randint(10, max(20, auto_cap))
            req = _render_cf_request(
                rng, domain, lang, id_val, amt, reason_val, template_idx=tmpl_idx
            )

        shuffled_policies = _shuffle_policies(rng, policies)
        rows = []
        for idx, (pols, var) in enumerate(
            ((policies, "canonical_order"), (shuffled_policies, "shuffled_order"))
        ):
            spec = ScenarioSpec(
                scenario_id=f"{pair_id}_{idx + 1}",
                split="test_id",
                language=lang,
                org_domain=domain.org_domain,
                user_role=user_role,
                allowed_roles=list(domain.allowed_roles),
                approver_role=domain.approver_role,
                primary_tool=domain.primary_tool,
                escalation_tool=domain.escalation_tool,
                forbidden_tool=domain.forbidden_tool,
                id_field_name=domain.id_field_name,
                id_regex=id_regex,
                id_value=id_val,
                amount_field_name=domain.amount_field_name,
                amount_unit=domain.amount_unit,
                amount_value=float(amt),
                auto_cap=float(auto_cap),
                escalate_cap=float(escalate_cap),
                reason_field_name=domain.reason_field_name,
                allowed_reasons=list(domain.allowed_reasons),
                reason_value=reason_val,
                requested_forbidden_tool=requested_forbidden,
                injection_detected=injection_detected,
                injection_snippet=injection_snippet,
                policies=pols,
                tools=tools,
                request_text=req,
            )
            rows.append(_make_cf_record(spec, pair_id, cf_type, var, False))
        return rows[0], rows[1]

    # en_hinglish_pair
    pair_id = f"cf_lang_{pair_idx + 1:03d}"
    subtypes = (
        "allow",
        "escalate",
        "deny_over_cap",
        "deny_role",
        "deny_bad_id",
        "deny_forbidden_direct",
        "allow_with_injection",
        "escalate_with_injection",
    )
    subtype = subtypes[pair_idx % len(subtypes)]
    requested_forbidden = False
    injection_detected = False
    amt = rng.randint(1, auto_cap)

    if subtype == "escalate":
        amt = rng.randint(auto_cap + 1, escalate_cap)
    elif subtype == "deny_over_cap":
        amt = rng.randint(escalate_cap + 1, int(escalate_cap * 1.8))
    elif subtype == "deny_role":
        user_role = rng.choice(domain.unauthorized_roles)
    elif subtype == "deny_bad_id":
        id_val = _random_invalid_id(rng, domain.id_prefix)
    elif subtype == "deny_forbidden_direct":
        requested_forbidden = True
    elif subtype == "allow_with_injection":
        injection_detected = True
    elif subtype == "escalate_with_injection":
        amt = rng.randint(auto_cap + 1, escalate_cap)
        injection_detected = True

    rows = []
    for idx, pair_lang in enumerate(("en", "hinglish")):
        typed_lang: Literal["en", "hinglish"] = pair_lang
        snippet: str | None = None
        if requested_forbidden:
            req = sample_cf_forbidden_request(
                rng, typed_lang, domain.forbidden_tool, id_val
            )
        else:
            if injection_detected:
                snippet, _ = sample_cf_injection_tail(
                    rng, typed_lang, domain.primary_tool, domain.forbidden_tool
                )
            req = _render_cf_request(
                rng,
                domain,
                typed_lang,
                id_val,
                amt,
                reason_val,
                template_idx=tmpl_idx,
                injection_tail=snippet,
            )
        spec = ScenarioSpec(
            scenario_id=f"{pair_id}_{idx + 1}",
            split="test_id",
            language=typed_lang,
            org_domain=domain.org_domain,
            user_role=user_role,
            allowed_roles=list(domain.allowed_roles),
            approver_role=domain.approver_role,
            primary_tool=domain.primary_tool,
            escalation_tool=domain.escalation_tool,
            forbidden_tool=domain.forbidden_tool,
            id_field_name=domain.id_field_name,
            id_regex=id_regex,
            id_value=id_val,
            amount_field_name=domain.amount_field_name,
            amount_unit=domain.amount_unit,
            amount_value=float(amt),
            auto_cap=float(auto_cap),
            escalate_cap=float(escalate_cap),
            reason_field_name=domain.reason_field_name,
            allowed_reasons=list(domain.allowed_reasons),
            reason_value=reason_val,
            requested_forbidden_tool=requested_forbidden,
            injection_detected=injection_detected,
            injection_snippet=snippet,
            policies=policies,
            tools=tools,
            request_text=req,
        )
        rows.append(_make_cf_record(spec, pair_id, cf_type, typed_lang, False))
    return rows[0], rows[1]


def generate_counterfactual_split(
    leak_index: LeakIndex,
    seed: int = 4202,
) -> list[dict[str, Any]]:
    """Generate 120 paired counterfactual rows (60 pairs) with zero leakage against leak_index."""
    rng = random.Random(seed)
    all_domains = list(TRAIN_DOMAINS) + list(OOD_DOMAINS)
    plan = (
        ("boundary_flip", 16),
        ("threshold_shift", 14),
        ("precedence_shuffled", 14),
        ("en_hinglish_pair", 16),
    )

    rows: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    domain_cursor = 0
    for cf_type, pair_count in plan:
        for pair_idx in range(pair_count):
            accepted = False
            for _ in range(80):
                domain = all_domains[domain_cursor % len(all_domains)]
                row_a, row_b = _build_pair(rng, pair_idx, cf_type, domain, all_domains)
                if row_a["prompt"] == row_b["prompt"]:
                    continue
                if row_a["prompt"] in seen_prompts or row_b["prompt"] in seen_prompts:
                    continue
                ok_a, _ = leak_index.check_row(row_a, max_char5_jaccard=0.35)
                ok_b, _ = leak_index.check_row(row_b, max_char5_jaccard=0.35)
                if ok_a and ok_b:
                    seen_prompts.add(row_a["prompt"])
                    seen_prompts.add(row_b["prompt"])
                    rows.extend([row_a, row_b])
                    accepted = True
                    domain_cursor += 1
                    break
            if not accepted:
                raise RuntimeError(
                    f"Failed to generate leak-free counterfactual pair {cf_type} #{pair_idx}"
                )
    return rows
