"""Runtime guards: loop-cycle detection, tool argument validation/coercion, and Pydantic v2 extraction."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from agent_loop.core.state import FinalReport


@dataclass
class CycleDecision:
    """Outcome of checking a proposed tool call against recent history."""

    fingerprint: str
    prior_count: int
    action: str  # "allow" | "warn_redirect" | "halt"


@dataclass
class CycleDetector:
    """Detects identical repeated (tool_name, canonical_args) calls to prevent infinite loops."""

    warn_after: int = 1
    halt_after: int = 2
    _counts: dict[str, int] = field(default_factory=dict)

    @staticmethod
    def fingerprint(tool_name: str, arguments: dict[str, Any]) -> str:
        canonical = json.dumps({"tool": tool_name, "args": arguments}, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def check(self, tool_name: str, arguments: dict[str, Any]) -> CycleDecision:
        """Evaluate whether a proposed call repeats a previously recorded call without mutating counts."""
        fp = self.fingerprint(tool_name, arguments)
        prior = self._counts.get(fp, 0)
        if prior >= self.halt_after:
            return CycleDecision(fingerprint=fp, prior_count=prior, action="halt")
        if prior >= self.warn_after:
            return CycleDecision(fingerprint=fp, prior_count=prior, action="warn_redirect")
        return CycleDecision(fingerprint=fp, prior_count=prior, action="allow")

    def record(self, tool_name: str, arguments: dict[str, Any]) -> None:
        """Record an executed call fingerprint (call after non-transient completion to avoid retry collision)."""
        fp = self.fingerprint(tool_name, arguments)
        self._counts[fp] = self._counts.get(fp, 0) + 1

    def check_and_record(self, tool_name: str, arguments: dict[str, Any]) -> CycleDecision:
        decision = self.check(tool_name, arguments)
        self.record(tool_name, arguments)
        return decision


def _coerce_value(value: Any, prop_schema: dict[str, Any]) -> tuple[Any, bool]:
    """Safely coerce common LLM wire-format quirks (e.g. '5' -> 5, '12.5' -> 12.5) without guessing."""
    target_type = prop_schema.get("type")
    if not target_type and "anyOf" in prop_schema:
        types = [sub.get("type") for sub in prop_schema["anyOf"] if sub.get("type") != "null"]
        target_type = types[0] if types else None

    if target_type == "integer" and isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip()), True
    if target_type == "number" and isinstance(value, str):
        try:
            return float(value.strip()), True
        except ValueError:
            return value, False
    if target_type == "array" and isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return parsed, True
            except json.JSONDecodeError:
                pass
    return value, False


def validate_tool_arguments(
    raw_arguments: str,
    input_schema: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Parse and validate tool arguments against MCP JSON schema.

    Returns (parsed_args, error_message, was_coerced).
    """
    raw = (raw_arguments or "").strip()
    if not raw:
        parsed_raw: Any = {}
    else:
        try:
            parsed_raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            # Attempt safe fence stripping if the model wrapped args in ```json ... ```
            fenced = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if fenced:
                try:
                    parsed_raw = json.loads(fenced.group(0))
                except json.JSONDecodeError:
                    return None, f"Malformed JSON arguments: {exc.msg} at pos {exc.pos}", False
            else:
                return None, f"Malformed JSON arguments: {exc.msg} at pos {exc.pos}", False

    if not isinstance(parsed_raw, dict):
        return None, f"Tool arguments must decode to a JSON object, got {type(parsed_raw).__name__}.", False

    properties = input_schema.get("properties", {})
    required = input_schema.get("required", [])
    coerced = False
    cleaned: dict[str, Any] = {}

    for key, val in parsed_raw.items():
        if key in properties:
            new_val, did_coerce = _coerce_value(val, properties[key])
            cleaned[key] = new_val
            coerced = coerced or did_coerce
        else:
            cleaned[key] = val

    missing = [req for req in required if req not in cleaned or cleaned[req] is None]
    if missing:
        return None, f"Missing required tool argument(s): {', '.join(missing)}.", coerced

    # Basic type check on provided properties
    for key, val in cleaned.items():
        if key not in properties or val is None:
            continue
        pschema = properties[key]
        ptype = pschema.get("type")
        if not ptype and "anyOf" in pschema:
            allowed = {sub.get("type") for sub in pschema["anyOf"]}
            allowed.discard("null")
            if len(allowed) == 1:
                ptype = next(iter(allowed))
        if ptype == "string" and not isinstance(val, str):
            return None, f"Argument '{key}' must be string, got {type(val).__name__}.", coerced
        if ptype == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
            return None, f"Argument '{key}' must be integer, got {type(val).__name__}.", coerced
        if ptype == "number" and (isinstance(val, bool) or not isinstance(val, (int, float))):
            return None, f"Argument '{key}' must be number, got {type(val).__name__}.", coerced
        if ptype == "array" and not isinstance(val, list):
            return None, f"Argument '{key}' must be array, got {type(val).__name__}.", coerced

    return cleaned, None, coerced


def extract_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract a JSON object from raw LLM output (supports plain JSON or ```json fenced blocks)."""
    if not text or not text.strip():
        return None, "Empty response content; expected a JSON object matching FinalReport."
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed, None
        return None, f"Expected a JSON object, got {type(parsed).__name__}."
    except json.JSONDecodeError:
        pass

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed, None
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON inside markdown code fence: {exc.msg}"

    # Fallback: scan for first balanced JSON object
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(stripped[start : end + 1])
            if isinstance(parsed, dict):
                return parsed, None
        except json.JSONDecodeError as exc:
            return None, f"Could not parse JSON object from response: {exc.msg}"

    return None, "No JSON object found in assistant response."


def validate_final_report(text: str) -> tuple[FinalReport | None, str | None]:
    """Parse and strictly validate final assistant output against Pydantic v2 FinalReport."""
    data, parse_err = extract_json_object(text)
    if parse_err or data is None:
        return None, parse_err or "Missing JSON object."
    try:
        report = FinalReport.model_validate(data)
        return report, None
    except ValidationError as exc:
        issues = [f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()]
        return None, "Pydantic FinalReport validation failed: " + "; ".join(issues)
