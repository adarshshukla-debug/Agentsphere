from .web_search import search_web


def research_destination(destination):
    """
    Search for general visitor information about a destination.

    Returns the normalized search results from the existing
    web-search service.
    """

    query = (
        f"official visitor information and things to do in "
        f"{destination}"
    )

    return search_web(
        query=query,
        max_results=3,
    )