from __future__ import annotations

import re
from typing import Iterable


def hit_at_5(retrieved: list[dict], ground_truth: dict) -> float | None:
    if not ground_truth["is_answerable"]:
        return None
    path = ground_truth["expected_doc_path"]
    evidence = ground_truth["expected_evidence_span"].lower()
    section = ground_truth["expected_section"].lower()
    for chunk in retrieved[:5]:
        doc_match = chunk["doc_path"].lower().endswith(path.lower()) or path.lower().endswith(chunk["doc_path"].lower())
        text_match = evidence in chunk["text"].lower() or section in chunk["section"].lower()
        if doc_match and text_match:
            return 1.0
    return 0.0


def mrr_at_5(retrieved: list[dict], ground_truth: dict) -> float | None:
    if not ground_truth["is_answerable"]:
        return None
    path = ground_truth["expected_doc_path"]
    evidence = ground_truth["expected_evidence_span"].lower()
    section = ground_truth["expected_section"].lower()
    for rank, chunk in enumerate(retrieved[:5], 1):
        doc_match = chunk["doc_path"].lower().endswith(path.lower()) or path.lower().endswith(chunk["doc_path"].lower())
        text_match = evidence in chunk["text"].lower() or section in chunk["section"].lower()
        if doc_match and text_match:
            return 1.0 / rank
    return 0.0


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def normalized_answer(text: str) -> str:
    text = text.lower()
    text = re.sub(r"(?:\[[^\]]+\]|【[^】]+】)", " ", text)
    text = text.replace("insufficient_context", "insufficient context")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def answer_correct(generated: str, ground_truth_answer: str, is_answerable: bool) -> float:
    generated_normalized = normalized_answer(generated)
    if not is_answerable:
        return 1.0 if generated_normalized.strip() == "insufficient context" or "insufficient_context" in generated_normalized else 0.0
    truth = normalized_answer(ground_truth_answer)
    if truth and truth in generated_normalized:
        return 1.0
    truth_words = set(truth.split())
    generated_words = set(generated_normalized.split())
    overlap = len(truth_words & generated_words) / max(len(truth_words), 1)
    key_truth_words = {word for word in truth_words if len(word) >= 4}
    key_overlap = len(key_truth_words & generated_words) / max(len(key_truth_words), 1)
    gold_tokens = truth.split()
    key_phrases = [
        " ".join(gold_tokens[index:index + 2])
        for index in range(len(gold_tokens) - 1)
        if all(len(token) >= 5 for token in gold_tokens[index:index + 2])
    ]
    phrase_match = any(phrase in generated_normalized for phrase in key_phrases)
    return 1.0 if overlap >= 0.45 or key_overlap >= 0.60 or phrase_match else 0.0
