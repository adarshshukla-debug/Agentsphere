from documents.services.answering import (
    GroundedAnswerError,
    generate_grounded_answer,
)

from .web_search import WebSearchError, search_web


class ResearchError(Exception):
    """
    Research could not be completed.
    """


RESEARCH_INSUFFICIENT_ANSWER = (
    "The available search results do not provide enough "
    "information to answer this question."
)


def research_question(*, query, max_results=5):
    """
    Search the web and generate a grounded research response.

    The generated source IDs are mapped back to the search results
    by the backend.
    """

    try:
        search_result = search_web(
            query=query,
            max_results=max_results,
        )

        sources = search_result["sources"]

        if not sources:
            return {
                "query": query,
                "retrieved_at": search_result["retrieved_at"],
                "status": "insufficient_evidence",
                "answer": RESEARCH_INSUFFICIENT_ANSWER,
                "sources": [],
            }

        # The existing grounded-answer service expects chunk-shaped
        # records. Give each search result a temporary ID for this call.
        source_lookup = {
            index: source
            for index, source in enumerate(sources, start=1)
        }

        chunks = [
            {
                "chunk_id": source_id,
                "document_id": 0,
                "filename": source["title"],
                "page_number": None,
                "chunk_index": source_id - 1,
                "text": source["snippet"],
            }
            for source_id, source in source_lookup.items()
        ]

        answer_result = generate_grounded_answer(
            question=query,
            chunks=chunks,
        )

    except (WebSearchError, GroundedAnswerError) as exc:
        raise ResearchError(
            "The research service is unavailable."
        ) from exc

    if answer_result["status"] == "insufficient_evidence":
        return {
            "query": query,
            "retrieved_at": search_result["retrieved_at"],
            "status": "insufficient_evidence",
            "answer": RESEARCH_INSUFFICIENT_ANSWER,
            "sources": [],
        }

    cited_sources = [
        source_lookup[source["chunk_id"]]
        for source in answer_result["sources"]
    ]

    return {
        "query": query,
        "retrieved_at": search_result["retrieved_at"],
        "status": "answered",
        "answer": answer_result["answer"],
        "sources": cited_sources,
    }