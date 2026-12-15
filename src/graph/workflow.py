from __future__ import annotations

from langgraph.graph import END, StateGraph

from src.config import Settings
from src.graph.nodes import generate_node, grade_relevance_node, retrieve_node, verify_faithfulness_node
from src.graph.state import RAGState
from src.observability import new_trace
from src.retrieval.search import Retriever


def build_workflow(retriever: Retriever, settings: Settings):
    workflow = StateGraph(RAGState)
    workflow.add_node("retrieve", lambda state: retrieve_node(state, retriever, settings))
    workflow.add_node("grade", grade_relevance_node)
    workflow.add_node("generate", lambda state: generate_node(state, settings))
    workflow.add_node("verify", verify_faithfulness_node)
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade")
    workflow.add_conditional_edges(
        "grade",
        lambda state: "generate" if "answer" not in state else "verify",
        {"generate": "generate", "verify": "verify"},
    )
    workflow.add_edge("generate", "verify")
    workflow.add_edge("verify", END)
    return workflow.compile()


def run_query(
    workflow,
    question: str,
    method: str,
    trace_dir: str = "logs",
) -> RAGState:
    trace = new_trace(question)
    state = workflow.invoke({
        "query": question,
        "method": method,
        "trace": trace,
    })
    trace.final_answer = state.get("answer", "")
    trace.total_latency_ms = (
        sum(call.latency_ms for call in trace.tool_calls)
        + sum(call.latency_ms for call in trace.llm_calls)
    )
    trace.write(trace_dir)
    state["trace"] = trace
    return state
