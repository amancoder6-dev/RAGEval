from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class LLMTrace:
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost: float
    input_preview: str = ""
    output_preview: str = ""


@dataclass
class ToolTrace:
    name: str
    arguments: dict[str, Any]
    result: Any
    latency_ms: float


@dataclass
class RequestTrace:
    trace_id: str
    timestamp: str
    user_input: str
    llm_calls: list[LLMTrace] = field(default_factory=list)
    tool_calls: list[ToolTrace] = field(default_factory=list)
    final_answer: str = ""
    total_cost: float = 0.0
    total_latency_ms: float = 0.0

    def write(self, trace_dir: str | Path) -> None:
        directory = Path(trace_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.trace_id}.jsonl"
        path.write_text(json.dumps(asdict(self), ensure_ascii=False) + "\n", encoding="utf-8")


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    # Conservative configurable estimate; actual provider pricing can differ.
    if "gpt-oss" in model:
        return (input_tokens * 0.0000002) + (output_tokens * 0.0000002)
    return (input_tokens * 0.000001) + (output_tokens * 0.000003)


def new_trace(user_input: str) -> RequestTrace:
    from datetime import datetime, timezone
    return RequestTrace(
        trace_id=str(uuid.uuid4()),
        timestamp=datetime.now(timezone.utc).isoformat(),
        user_input=user_input,
    )
