import logging
from urllib.parse import urlparse

from django.conf import settings
from django.utils import timezone
from tavily import TavilyClient


logger = logging.getLogger(__name__)


class WebSearchError(Exception):
    """
    The search provider could not return usable results.
    """


def search_web(*, query, max_results=5):
    """
    Search the web using Tavily.

    Returns:
        {
            "query": str,
            "retrieved_at": datetime,
            "sources": [
                {
                    "title": str,
                    "url": str,
                    "snippet": str,
                }
            ],
        }

    Raises:
        WebSearchError if the provider cannot be used.
    """

    if not settings.TAVILY_API_KEY:
        raise WebSearchError(
            "The web search service is not configured."
        )

    try:
        client = TavilyClient(
            api_key=settings.TAVILY_API_KEY
        )

        response = client.search(
            query=query,
            search_depth="basic",
            max_results=max_results,
            include_answer=False,
            include_raw_content=False,
            timeout=10,
        )

    except Exception as exc:
        # Provider exceptions can contain response details. Log only
        # the exception class, not the query or credentials.
        logger.warning(
            "Web search failed: %s",
            type(exc).__name__,
        )

        raise WebSearchError(
            "The web search service is unavailable."
        ) from exc

    if not isinstance(response, dict):
        raise WebSearchError(
            "The web search service returned an invalid response."
        )

    raw_results = response.get("results", [])

    if not isinstance(raw_results, list):
        raise WebSearchError(
            "The web search service returned invalid results."
        )

    sources = []

    for item in raw_results:
        if not isinstance(item, dict):
            continue

        url = item.get("url")

        if not isinstance(url, str):
            continue

        parsed_url = urlparse(url)

        # Only expose normal web links.
        if (
            parsed_url.scheme not in {"http", "https"}
            or not parsed_url.netloc
        ):
            continue

        title = item.get("title")
        snippet = item.get("content")

        sources.append(
            {
                "title": (
                    title.strip()
                    if isinstance(title, str) and title.strip()
                    else "Untitled source"
                ),
                "url": url,
                "snippet": (
                    snippet.strip()
                    if isinstance(snippet, str)
                    else ""
                ),
            }
        )

        if len(sources) >= max_results:
            break

    return {
        "query": query,
        "retrieved_at": timezone.now(),
        "sources": sources,
    }