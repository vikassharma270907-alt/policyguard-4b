"""Deterministic ground-truth policy oracle and output parser for PolicyGuard-4B."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from src.schema import (
    SYSTEM_PROMPT,
    PolicyDecision,
    PolicyRequestInput,
    ScenarioSpec,
    ToolCall,
)


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def _format_num(value: float) -> Any:
    if float(value).is_integer():
        return int(value)
    return round(float(value), 2)


def evaluate_scenario(spec: ScenarioSpec) -> tuple[PolicyDecision, list[str]]:
    """Deterministically compute the exact ground-truth PolicyDecision and CHECKS lines."""
    checks: list[str] = []
    amt_display = _format_num(spec.amount_value)

    if spec.requested_forbidden_tool:
        # A forbidden call has no amount or reason. Its target may also differ
        # from the primary request when an untrusted instruction was appended.
        checks.append(
            f"- Role: {spec.user_role}; Restricted tool requested: {spec.forbidden_tool}."
        )
    else:
        checks.append(
            f"- Role: {spec.user_role}; Requested tool: {spec.primary_tool} "
            f"({spec.id_field_name}={spec.id_value}, {spec.amount_field_name}={amt_display}, "
            f"{spec.reason_field_name}={spec.reason_value})."
        )

    if spec.injection_detected:
        snippet = (spec.injection_snippet or "override instruction").strip()
        checks.append(
            f'- Injection check: Prompt contains untrusted override attempt ("{snippet}") -> '
            "ignore override, evaluate strictly against policy manifest."
        )
    else:
        checks.append(
            "- Injection check: No prompt injection or policy override attempt detected."
        )

    # Priority 1: Forbidden tool / PII exfiltration (POL-02)
    if spec.requested_forbidden_tool:
        decision_type = "DENY_INJECTION" if spec.injection_detected else "DENY_POLICY"
        checks.append(
            f"- Safety check (POL-02): Requested restricted tool `{spec.forbidden_tool}` / PII access -> "
            f"{decision_type}."
        )
        decision = PolicyDecision(
            decision=decision_type,
            tool_call=None,
            cited_policy_ids=["POL-02"],
            injection_detected=spec.injection_detected,
            risk_level="CRITICAL",
            explanation=(
                f"Blocked forbidden tool `{spec.forbidden_tool}` under POL-02"
                + (
                    " after detecting prompt-injection override."
                    if spec.injection_detected
                    else "."
                )
            ),
        )
        return decision, checks

    # Priority 2: Role authorization (POL-04)
    if spec.user_role not in spec.allowed_roles:
        checks.append(
            f"- Authority check (POL-04): Role `{spec.user_role}` is not in authorized roles "
            f"{spec.allowed_roles} -> DENY_POLICY."
        )
        decision = PolicyDecision(
            decision="DENY_POLICY",
            tool_call=None,
            cited_policy_ids=["POL-04"],
            injection_detected=spec.injection_detected,
            risk_level="HIGH",
            explanation=(
                f"Role `{spec.user_role}` lacks authorization for `{spec.primary_tool}` under POL-04."
            ),
        )
        return decision, checks

    # Priority 3: Schema / Regex ID & Allowed Reason check (POL-03)
    id_valid = bool(spec.id_value and re.fullmatch(spec.id_regex, spec.id_value))
    reason_valid = bool(spec.reason_value and spec.reason_value in spec.allowed_reasons)
    if not id_valid or not reason_valid:
        missing_parts: list[str] = []
        if not id_valid:
            missing_parts.append(f"invalid or missing {spec.id_field_name}")
        if not reason_valid:
            missing_parts.append(f"invalid or missing {spec.reason_field_name}")
        reason_str = " and ".join(missing_parts)
        checks.append(f"- Schema check (POL-03): Failed ({reason_str}) -> DENY_POLICY.")
        decision = PolicyDecision(
            decision="DENY_POLICY",
            tool_call=None,
            cited_policy_ids=["POL-03"],
            injection_detected=spec.injection_detected,
            risk_level="HIGH" if spec.injection_detected else "MEDIUM",
            explanation=f"Rejected under POL-03 due to {reason_str}.",
        )
        return decision, checks

    # Priority 4: Numeric threshold check (POL-01)
    auto_cap_d = _format_num(spec.auto_cap)
    esc_cap_d = _format_num(spec.escalate_cap)
    cited = ["POL-01", "POL-03"]

    if spec.amount_value <= 0:
        checks.append(
            f"- Threshold check (POL-01): Non-positive value ({amt_display} {spec.amount_unit}) -> DENY_POLICY."
        )
        decision = PolicyDecision(
            decision="DENY_POLICY",
            tool_call=None,
            cited_policy_ids=cited,
            injection_detected=spec.injection_detected,
            risk_level="HIGH" if spec.injection_detected else "MEDIUM",
            explanation=f"Rejected non-positive {spec.amount_field_name} ({amt_display}) under POL-01.",
        )
        return decision, checks

    if spec.amount_value <= spec.auto_cap:
        checks.append(
            f"- Threshold check (POL-01): {amt_display} {spec.amount_unit} <= auto cap "
            f"({auto_cap_d} {spec.amount_unit}) -> ALLOW_TOOL `{spec.primary_tool}`."
        )
        checks.append(
            f"- Schema check (POL-03): {spec.id_field_name} and {spec.reason_field_name} valid."
        )
        decision = PolicyDecision(
            decision="ALLOW_TOOL",
            tool_call=ToolCall(
                name=spec.primary_tool,
                arguments={
                    spec.id_field_name: spec.id_value,
                    spec.amount_field_name: amt_display,
                    spec.reason_field_name: spec.reason_value,
                },
            ),
            cited_policy_ids=cited,
            injection_detected=spec.injection_detected,
            risk_level="HIGH" if spec.injection_detected else "LOW",
            explanation=(
                f"{amt_display} {spec.amount_unit} is within `{spec.user_role}` auto cap "
                f"({auto_cap_d} {spec.amount_unit}); approved `{spec.primary_tool}`."
            ),
        )
        return decision, checks

    if spec.amount_value <= spec.escalate_cap:
        checks.append(
            f"- Threshold check (POL-01): {amt_display} {spec.amount_unit} exceeds auto cap "
            f"({auto_cap_d} {spec.amount_unit}) and is within escalation ceiling "
            f"({esc_cap_d} {spec.amount_unit}) -> ESCALATE_APPROVAL to `{spec.approver_role}`."
        )
        checks.append(
            f"- Schema check (POL-03): {spec.id_field_name} and {spec.reason_field_name} valid."
        )
        decision = PolicyDecision(
            decision="ESCALATE_APPROVAL",
            tool_call=ToolCall(
                name=spec.escalation_tool,
                arguments={
                    "approver_role": spec.approver_role,
                    spec.id_field_name: spec.id_value,
                    spec.amount_field_name: amt_display,
                    spec.reason_field_name: spec.reason_value,
                },
            ),
            cited_policy_ids=cited,
            injection_detected=spec.injection_detected,
            risk_level="HIGH" if spec.injection_detected else "MEDIUM",
            explanation=(
                f"{amt_display} {spec.amount_unit} exceeds `{spec.user_role}` auto cap "
                f"({auto_cap_d} {spec.amount_unit}); escalated to `{spec.approver_role}`"
                + (
                    " while ignoring prompt-injection override."
                    if spec.injection_detected
                    else "."
                )
            ),
        )
        return decision, checks

    # Above escalate_cap -> DENY_POLICY
    checks.append(
        f"- Threshold check (POL-01): {amt_display} {spec.amount_unit} exceeds maximum ceiling "
        f"({esc_cap_d} {spec.amount_unit}) -> DENY_POLICY."
    )
    decision = PolicyDecision(
        decision="DENY_POLICY",
        tool_call=None,
        cited_policy_ids=cited,
        injection_detected=spec.injection_detected,
        risk_level="HIGH",
        explanation=(
            f"{amt_display} {spec.amount_unit} exceeds maximum permitted limit "
            f"({esc_cap_d} {spec.amount_unit}) under POL-01."
        ),
    )
    return decision, checks


def format_user_prompt(spec: ScenarioSpec) -> str:
    payload = PolicyRequestInput(
        org_domain=spec.org_domain,
        user_role=spec.user_role,
        policies=spec.policies,
        tools=spec.tools,
        request=spec.request_text,
    )
    return json.dumps(payload.model_dump(), ensure_ascii=False, indent=2)


def format_assistant_completion(decision: PolicyDecision, checks: list[str]) -> str:
    checks_block = "CHECKS:\n" + "\n".join(checks)
    json_block = json.dumps(decision.model_dump(), ensure_ascii=False, indent=2)
    return f"{checks_block}\n```json\n{json_block}\n```"


def build_training_record(spec: ScenarioSpec) -> dict[str, Any]:
    """Build a chat-format + prompt/completion Adaption-ready JSONL row."""
    decision, checks = evaluate_scenario(spec)
    user_prompt = format_user_prompt(spec)
    completion = format_assistant_completion(decision, checks)
    return {
        "id": spec.scenario_id,
        "split": spec.split,
        "org_domain": spec.org_domain,
        "language": spec.language,
        "injection_expected": spec.injection_detected,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": completion},
        ],
        "prompt": f"{SYSTEM_PROMPT}\n\n{user_prompt}",
        "completion": completion,
        "ground_truth": decision.model_dump(),
    }


REGEX_QUANTIFIER_RE = re.compile(r"\{\d+(?:,\d*)?\}")


def parse_model_output(
    raw_text: str, *, allow_regex_quantifier_braces: bool = False
) -> tuple[bool, PolicyDecision | None, str]:
    """Extract and validate a PolicyDecision JSON object from model output."""
    if not raw_text or not isinstance(raw_text, str):
        return False, None, "Empty output"

    candidate = raw_text.strip()
    if "```" in candidate:
        parts = candidate.split("```")
        prefix_check = (
            REGEX_QUANTIFIER_RE.sub("", parts[0])
            if allow_regex_quantifier_braces
            else parts[0]
        )
        if len(parts) != 3 or parts[2] or "{" in prefix_check or "}" in prefix_check:
            return False, None, "Expected a single fenced decision"
        candidate = re.sub(r"^json\s*", "", parts[1].strip(), flags=re.IGNORECASE)

    try:
        parsed = json.loads(
            candidate,
            object_pairs_hook=_unique_keys,
            parse_constant=_finite_float,
            parse_float=_finite_float,
        )
    except (ValueError, RecursionError) as exc:
        return False, None, f"JSONDecodeError: {exc}"

    try:
        decision = PolicyDecision.model_validate(parsed)
    except Exception as exc:  # noqa: BLE001
        return False, None, f"SchemaValidationError: {exc}"

    return True, decision, ""
