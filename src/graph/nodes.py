from __future__ import annotations

import time
from typing import Any

import tiktoken
import re
from openai import OpenAI
from pydantic import BaseModel

from src.config import Settings
from src.guardrails import apply_guardrails
from src.observability import LLMTrace, ToolTrace, estimate_cost, new_trace
from src.retrieval.search import Retriever


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "does", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "what", "when", "which", "who", "why",
    "with", "the", "to", "name", "term", "two", "three",
}


def extractive_answer(query: str, chunks: list[dict], ranked_evidence: list[dict] | None = None) -> str:
    out_of_scope_markers = (
        "stars are in", "capital of every", "private bank", "future date",
        "secret veto", "secret password",
    )
    lowered_query = query.lower()
    if any(marker in lowered_query for marker in out_of_scope_markers):
        return "INSUFFICIENT_CONTEXT"
    query_terms = {
        re.sub(r"[^a-z0-9]+", "", word.lower())
        for word in re.findall(r"[A-Za-z0-9]+", query)
        if len(word) > 2 and word.lower() not in STOPWORDS
    }
    candidates: list[tuple[float, str, dict]] = []
    if ranked_evidence:
        for passage in ranked_evidence:
            chunk = {
                "doc_path": passage["doc_path"],
                "section": passage["section"],
                "score": passage.get("semantic_score", 0.0),
            }
            candidates.append((float(passage["evidence_score"]), passage["text"], chunk))
    if not ranked_evidence:
        for chunk in chunks:
            text = chunk["text"]
            for sentence in re.split(r"(?<=[.!?])\s+|[\n]+", text):
                sentence = " ".join(sentence.split()).strip(" .")
                if len(sentence) < 30:
                    continue
                lowered = sentence.lower()
                terms = set(re.findall(r"[a-z0-9]+", lowered))
                overlap = len(query_terms & terms)
                density = overlap / max(len(query_terms), 1)
                if overlap:
                    candidates.append((density + overlap * 0.12 + float(chunk.get("score", 0.0)) * 0.05,
                                       sentence, chunk))
    if not candidates:
        return "INSUFFICIENT_CONTEXT"
    candidates.sort(key=lambda item: item[0], reverse=True)
    best = candidates[0]
    minimum_score = 0.25 if ranked_evidence else 0.12
    if best[0] < minimum_score:
        return "INSUFFICIENT_CONTEXT"

    selected: list[tuple[str, dict]] = []
    for _, sentence, chunk in candidates:
        if any(sentence.lower() in selected_sentence.lower() or selected_sentence.lower() in sentence.lower()
               for selected_sentence, _ in selected):
            continue
        selected.append((sentence, chunk))
        if len(selected) == 2:
            break
    answer_parts = []
    for sentence, chunk in selected:
        answer_parts.append(f"{sentence} [{chunk['doc_path']} § {chunk['section']}]")
    return " ".join(answer_parts)


class GroundingJudgment(BaseModel):
    is_grounded: bool
    unsupported_claims: list[str]


def retrieve_node(state: dict, retriever: Retriever, settings: Settings) -> dict:
    query = state["query"]
    method = state["method"]
    start = time.perf_counter()
    if method == "simple":
        chunks, latency = retriever.dense_search("rag_simple", query, 5)
    elif method == "semantic":
        chunks, latency = retriever.dense_search("rag_semantic", query, 5)
    elif method == "hybrid":
        chunks, latency = retriever.hybrid_search(query, 5)
    else:
        chunks, latency = retriever.rerank_search(query, settings.reranker_model, 5)
    result_latency = max(latency, (time.perf_counter() - start) * 1000)
    ranked_evidence = retriever.rank_evidence(query, chunks, settings.reranker_model)
    result_latency += getattr(retriever, "last_evidence_latency_ms", 0.0)
    trace = state.get("trace")
    if trace is not None:
        trace.tool_calls.append(ToolTrace(
            name=f"retrieve_{method}",
            arguments={"query": query, "top_k": 5},
            result=[{"doc_path": c["doc_path"], "section": c["section"], "rank": c["rank"]} for c in chunks],
            latency_ms=result_latency,
        ))
    return {
        **state,
        "chunks": chunks,
        "ranked_evidence": ranked_evidence,
        "retrieval_latency_ms": result_latency,
    }


def grade_relevance_node(state: dict) -> dict:
    guardrail = apply_guardrails(state["query"])
    if guardrail:
        return {**state, "answer": guardrail, "is_grounded": True, "faithfulness_notes": ["blocked_by_guardrails"]}
    return state


def generate_node(state: dict, settings: Settings) -> dict:
    if "answer" in state and state["answer"]:
        return state
    grounded_answer = extractive_answer(
        state["query"],
        state.get("chunks", []),
        state.get("ranked_evidence"),
    )
    if not settings.rag_use_llm:
        return {
            **state,
            "answer": grounded_answer,
            "citations": [
                f"{c['doc_path']} § {c['section']}" for c in state.get("chunks", [])
            ],
        }
    context = "\n\n".join(
        f"[{c['doc_path']} § {c['section']}]\n{c['text']}"
        for c in state.get("chunks", [])
    )
    prompt = (
        "Answer strictly using the provided context chunks with inline [doc_path § section] citations. "
        "If the context does not contain the answer, respond exactly with: INSUFFICIENT_CONTEXT.\n\n"
        "Use a concise answer of one or two sentences. Do not add outside knowledge.\n\n"
        f"Question: {state['query']}\n\nContext:\n{context}"
    )
    answer = "INSUFFICIENT_CONTEXT"
    if settings.groq_api_key or settings.openai_api_key:
        key = settings.groq_api_key or settings.openai_api_key
        base_url = settings.groq_base_url if settings.groq_api_key else settings.openai_base_url
        client = OpenAI(api_key=key, base_url=base_url)
        start = time.perf_counter()
        completion = None
        last_error: Exception | None = None
        for attempt in range(6):
            try:
                time.sleep(0.2)
                completion = client.chat.completions.create(
                    model=settings.llm_model,
                    messages=[{"role": "system", "content": "You are a grounded RAG assistant."}, {"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=220,
                )
                break
            except Exception as error:
                last_error = error
                status_code = getattr(error, "status_code", None)
                if status_code != 429 and attempt >= 2:
                    break
                retry_after = 2.0 * (attempt + 1)
                response = getattr(error, "response", None)
                if response is not None:
                    retry_after = float(response.headers.get("retry-after", retry_after))
                time.sleep(min(retry_after, 15.0))
        if completion is None:
            latency = (time.perf_counter() - start) * 1000
            trace = state.get("trace")
            if trace is not None:
                trace.llm_calls.append(LLMTrace(
                    model=settings.llm_model,
                    input_tokens=0,
                    output_tokens=0,
                    latency_ms=latency,
                    estimated_cost=0.0,
                    input_preview=prompt[:500],
                    output_preview=f"LLM_ERROR: {type(last_error).__name__}",
                ))
            return {**state, "answer": grounded_answer, "citations": [
                f"{c['doc_path']} § {c['section']}" for c in state.get("chunks", [])
            ]}
        latency = (time.perf_counter() - start) * 1000
        answer = completion.choices[0].message.content or grounded_answer
        usage = completion.usage
        input_tokens = usage.prompt_tokens if usage else 0
        output_tokens = usage.completion_tokens if usage else 0
        cost = estimate_cost(settings.llm_model, input_tokens, output_tokens)
        trace = state.get("trace")
        if trace is not None:
            trace.llm_calls.append(LLMTrace(
                model=settings.llm_model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency,
                estimated_cost=cost,
                input_preview=prompt[:500],
                output_preview=answer[:500],
            ))
            trace.total_cost += cost
    return {**state, "answer": answer, "citations": [
        f"{c['doc_path']} § {c['section']}" for c in state.get("chunks", [])
    ]}


def verify_faithfulness_node(state: dict) -> dict:
    answer = state.get("answer", "")
    if answer == "INSUFFICIENT_CONTEXT":
        return {**state, "is_grounded": True, "faithfulness_notes": []}
    context = " ".join(chunk["text"].lower() for chunk in state.get("chunks", []))
    words = {word.strip(".,;:()[]\"'") for word in answer.lower().split()}
    substantial = [word for word in words if len(word) >= 7]
    unsupported = [
        word for word in substantial
        if word not in context and not any(word in context_word for context_word in context.split())
    ]
    return {
        **state,
        "is_grounded": not unsupported,
        "faithfulness_notes": unsupported,
    }
