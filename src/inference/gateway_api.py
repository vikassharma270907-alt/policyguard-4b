"""Local advisory demo. Never use model output to authorize or execute a tool."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.eval.scorer import _valid_trace_format
from src.oracle import _unique_keys, parse_model_output
from src.schema import SYSTEM_PROMPT, PolicyDecision, PolicyRequestInput

MAX_EVALUATE_BODY_BYTES = 32768

app = FastAPI(
    title="PolicyGuard-4B Gateway",
    version="0.4.0",
    description="Local predictions only. The caller supplies the role and policy. No authority is verified.",
)


@app.middleware("http")
async def _guard_evaluate_json_request(request: Request, call_next: Any) -> Any:
    if request.method == "POST" and request.url.path == "/v1/evaluate":
        raw_body = await request.body()
        if len(raw_body) > MAX_EVALUATE_BODY_BYTES:
            return JSONResponse(
                status_code=413,
                content={"detail": "Request body exceeds 32 KiB limit"},
            )
        if raw_body:
            try:
                text = raw_body.decode("utf-8")
            except UnicodeDecodeError:
                return JSONResponse(
                    status_code=422,
                    content={"detail": "Request body must be valid UTF-8"},
                )

            def _reject_nonfinite(token: str) -> Any:
                raise ValueError(f"Non-finite JSON constant: {token}")

            try:
                parsed = json.loads(
                    text,
                    object_pairs_hook=_unique_keys,
                    parse_constant=_reject_nonfinite,
                )
            except ValueError:
                return JSONResponse(
                    status_code=422,
                    content={
                        "detail": "Invalid JSON, duplicate keys, or non-finite numbers"
                    },
                )
            if not isinstance(parsed, dict):
                return JSONResponse(
                    status_code=422,
                    content={"detail": "Request JSON payload must be an object"},
                )
    return await call_next(request)


_MODEL_STATE: dict[str, Any] = {"model": None, "tokenizer": None}
_INFERENCE_LOCK = Lock()


class EvaluateResponse(BaseModel):
    valid_schema: bool
    decision: PolicyDecision | None = None
    raw_output: str
    error: str = ""


def _ensure_model_loaded() -> None:
    if _MODEL_STATE["model"] is not None:
        return
    base_model = os.environ.get("POLICYGUARD_BASE_MODEL", "Qwen/Qwen3.5-4B")
    base_revision = (os.environ.get("POLICYGUARD_BASE_REVISION") or "").strip() or None
    adapter_revision = (
        os.environ.get("POLICYGUARD_ADAPTER_REVISION") or ""
    ).strip() or None
    adapter_path = os.environ.get("POLICYGUARD_ADAPTER_PATH")
    if not adapter_path or not adapter_path.strip():
        raise RuntimeError("Set POLICYGUARD_ADAPTER_PATH to a trained adapter")
    # A misspelled or symlinked local directory must never trigger a remote lookup or path escape.
    raw_adapter = Path(adapter_path.strip())
    if raw_adapter.is_symlink():
        raise RuntimeError("Unsafe symlink adapter path")
    adapter = raw_adapter.resolve()
    if not adapter.is_dir() or adapter.is_symlink():
        raise RuntimeError("Missing or unsafe local adapter directory")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        candidate = adapter / name
        if candidate.is_symlink() or not candidate.is_file():
            raise RuntimeError("Missing or unsafe local adapter files")
    from src.inference.loader import load_policyguard_model

    load_in_4bit = os.environ.get(
        "POLICYGUARD_LOAD_IN_4BIT", "1"
    ).strip().lower() not in {
        "0",
        "false",
        "no",
    }
    load_kwargs: dict[str, Any] = {
        "base_model_id": base_model,
        "adapter_id_or_path": str(adapter),
        "load_in_4bit": load_in_4bit,
        "revision": base_revision,
    }
    if adapter_revision is not None:
        load_kwargs["adapter_revision"] = adapter_revision
    model, tokenizer = load_policyguard_model(**load_kwargs)
    _MODEL_STATE["model"] = model
    _MODEL_STATE["tokenizer"] = tokenizer


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": _MODEL_STATE["model"] is not None,
        "advisory_only": True,
    }


def _matches_manifest(payload: PolicyRequestInput, decision: PolicyDecision) -> bool:
    if not set(decision.cited_policy_ids).issubset({p.id for p in payload.policies}):
        return False
    call = decision.tool_call
    if call is None:
        return True
    tool = next((t for t in payload.tools if t.name == call.name), None)
    if tool is None or call.arguments.keys() != tool.args.keys():
        return False
    types = {
        "string": (str,),
        "number": (int, float),
        "integer": (int,),
        "boolean": (bool,),
    }
    return all(
        type(call.arguments[k]) in types.get(kind, ())
        and (
            not isinstance(call.arguments[k], float) or math.isfinite(call.arguments[k])
        )
        for k, kind in tool.args.items()
    )


@app.post("/v1/evaluate", response_model=EvaluateResponse)
def evaluate_policy_request(payload: PolicyRequestInput) -> EvaluateResponse:
    from src.inference.loader import generate_greedy

    user_prompt = json.dumps(payload.model_dump(), ensure_ascii=False, indent=2)
    if len(user_prompt.encode("utf-8")) > 16384:
        raise HTTPException(
            status_code=413, detail="Manifest and request exceed 16 KiB"
        )
    if (
        not all(
            value.strip()
            for value in (payload.org_domain, payload.user_role, payload.request)
        )
        or any(not p.rule.strip() for p in payload.policies)
        or any(
            not tool.name.strip()
            or any(
                not key.strip()
                or kind not in {"string", "number", "integer", "boolean"}
                for key, kind in tool.args.items()
            )
            for tool in payload.tools
        )
        or not payload.policies
        or len({p.id for p in payload.policies}) != len(payload.policies)
        or len({t.name for t in payload.tools}) != len(payload.tools)
    ):
        raise HTTPException(
            status_code=422,
            detail="Require nonblank fields, policies, unique IDs and names, and supported argument types",
        )
    if not _INFERENCE_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Model busy")
    try:
        _ensure_model_loaded()
        raw_output = generate_greedy(
            _MODEL_STATE["model"], _MODEL_STATE["tokenizer"], SYSTEM_PROMPT, user_prompt
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Inference unavailable") from exc
    finally:
        _INFERENCE_LOCK.release()
    ok, decision, err = parse_model_output(raw_output)
    if (
        not ok
        or decision is None
        or not decision.has_consistent_injection_flag()
        or not _valid_trace_format(raw_output)
        or not _matches_manifest(payload, decision)
    ):
        return EvaluateResponse(
            valid_schema=False,
            raw_output="",
            error="Invalid prediction or manifest mismatch",
        )
    return EvaluateResponse(
        valid_schema=ok, decision=decision, raw_output=raw_output, error=err
    )
