"""Route a reply request to ordinary chat, document RAG, or web research."""

from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from chat.services.travel_enrichment import enrich_travel_itinerary
from chat.services.llm import LLMServiceError, generate_assistant_reply
from chat.services.reply import build_reply
from chat.services.research import ResearchError, research_question
import json

from chat.graphs.travel_graph import prepare_trip_with_graph
from chat.services.itinerary import build_itinerary

class ReplyGraphState(TypedDict, total=False):
    conversation: Any
    user: Any
    question: str
    history: list[dict[str, str]]
    mode: Literal["auto", "research","travel"]
    selected_document_ids: list[int]
    route: Literal["chat", "document", "research","travel"]
    reply: dict[str, Any]
    travel_details: dict[str, Any]

def select_route(state: ReplyGraphState) -> dict:
    mode = state.get("mode", "auto")
    selected_ids = list(
            state["conversation"].documents.values_list("id", flat=True)
        )

    if mode == "research":
        route = "research"
    elif mode == "travel":
        route = "travel"
    elif selected_ids:
        route = "document"
    else:
        route = "chat"

    return {
        "selected_document_ids": selected_ids,
        "route": route,
    }


def choose_route(
    state: ReplyGraphState,
) -> Literal["chat", "document", "research", "travel"]:
    return state["route"]


def chat_node(state: ReplyGraphState) -> dict:
    return {
        "reply": {
            "content": generate_assistant_reply(state["history"]),
            "answer_status": "",
            "source_chunk_ids": [],
            "web_sources": [],
        }
    }


def document_node(state: ReplyGraphState) -> dict:
    return {
        "reply": build_reply(
            conversation=state["conversation"],
            user=state["user"],
            question=state["question"],
            history=state["history"],
            selected_document_ids=state["selected_document_ids"],
        )
    }


def research_node(state: ReplyGraphState) -> dict:
    try:
        result = research_question(
            query=state["question"],
            max_results=5,
        )
    except ResearchError as exc:
        raise LLMServiceError("The research workflow is unavailable.") from exc

    return {
        "reply": {
            "content": result["answer"],
            "answer_status": result["status"],
            "source_chunk_ids": [],
            "web_sources": result["sources"],
        }
    }

def travel_node(state: ReplyGraphState):
    """
    Prepare a trip and add requested optional travel information.
    """

    details = state["travel_details"]

    prepared = prepare_trip_with_graph(details)

    if prepared["status"] == "ready":
        travel_result = build_itinerary(prepared)

        travel_result = enrich_travel_itinerary(
            itinerary=travel_result,
            details=details,
        )

    else:
        travel_result = prepared

    return {
        "reply": {
            "content": json.dumps(
                travel_result,
                ensure_ascii=False,
            ),
            "answer_status": travel_result["status"],
            "source_chunk_ids": [],
            "web_sources": [],
        }
    }

def create_reply_graph():
    builder = StateGraph(ReplyGraphState)
    builder.add_node("select_route", select_route)
    builder.add_node("chat", chat_node)
    builder.add_node("document", document_node)
    builder.add_node("research", research_node)
    builder.add_node("travel", travel_node)

    builder.add_edge(START, "select_route")
    builder.add_conditional_edges(
        "select_route",
        choose_route,
        {"chat": "chat", "document": "document", "research": "research","travel": "travel",},
    )
    for node in ("chat", "document", "research","travel"):
        builder.add_edge(node, END)

    return builder.compile()


reply_graph = create_reply_graph()


def build_graph_reply(
    *,
    conversation,
    user,
    question,
    history,
    mode="auto",
    travel_details=None,
):
    result = reply_graph.invoke(
        {
            "conversation": conversation,
            "user": user,
            "question": question,
            "history": history,
            "mode": mode,
            "travel_details": travel_details or {},
        }
    )
    return result["reply"]
