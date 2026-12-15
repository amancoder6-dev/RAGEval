from __future__ import annotations

from pydantic import BaseModel, Field

from src.evaluation.metrics import answer_correct


class JudgedAnswer(BaseModel):
    correct: bool = Field(description="Whether the answer is factually correct")
    faithfulness: float = Field(ge=0.0, le=1.0)
    rationale: str


def deterministic_judge(generated: str, ground_truth_answer: str, is_answerable: bool, context: str) -> JudgedAnswer:
    correct = answer_correct(generated, ground_truth_answer, is_answerable) >= 1.0
    lowered = generated.lower()
    if lowered.strip() in {"insufficient_context", "insufficient context"}:
        faithfulness = 1.0
    else:
        answer_terms = {
            word.strip(".,;:()[]\"'")
            for word in lowered.split()
            if len(word.strip(".,;:()[]\"'")) >= 7
        }
        context_terms = set(context.lower().split())
        supported = sum(
            1 for term in answer_terms
            if term in context.lower() or any(term in context_word for context_word in context_terms)
        )
        coverage = supported / max(len(answer_terms), 1)
        faithfulness = 1.0 if coverage >= 0.70 else coverage
    return JudgedAnswer(
        correct=correct,
        faithfulness=faithfulness,
        rationale="Deterministic exact/semantic overlap check",
    )
