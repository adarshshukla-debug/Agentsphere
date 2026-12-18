import logging

from asgiref.sync import async_to_sync

from .activity_planner import (
    ActivityPlannerError,
    generate_activity_suggestions,
)
from .currency_mcp import (
    CurrencyToolError,
    convert_currency_with_mcp,
)
from .destination_research import research_destination
from .weather import WeatherError, get_trip_weather
from .web_search import WebSearchError


logger = logging.getLogger(__name__)


def enrich_travel_itinerary(*, itinerary, details):
    """
    Add requested optional travel information.

    The input itinerary is updated and returned.

    External failures are represented as unavailable sections,
    while the basic itinerary remains usable.
    """

    if details.get("include_weather", False):
        _add_weather(itinerary, details)

    if details.get("include_destination_research", False):
        _add_destination_research(itinerary, details)

    if details.get("target_currency"):
        _add_currency_conversion(itinerary, details)

    return itinerary


def _add_weather(itinerary, details):
    try:
        itinerary["weather"] = get_trip_weather(
            destination=details["destination"],
            start_date=details["start_date"],
            end_date=details["end_date"],
        )

    except WeatherError:
        itinerary["weather"] = {
            "status": "unavailable",
            "coverage": "unavailable",
            "days": [],
            "note": "Weather could not be retrieved.",
        }

        itinerary["limitations"].append(
            "Weather data is currently unavailable."
        )


def _add_destination_research(itinerary, details):
    try:
        research = research_destination(
            details["destination"]
        )

    except WebSearchError:
        itinerary["destination_research"] = {
            "status": "unavailable",
            "sources": [],
        }

        itinerary["limitations"].append(
            "Destination research is currently unavailable."
        )

        if details.get("generate_activity_suggestions", False):
            itinerary["activity_suggestions"] = {
                "status": "unavailable",
                "days": [],
            }

        return

    sources = research["sources"]

    itinerary["destination_research"] = {
        "status": "available" if sources else "no_results",

        # The search service returns a datetime. Convert it now so
        # the final itinerary can be serialized as JSON.
        "retrieved_at": research["retrieved_at"].isoformat(),

        "sources": sources,
    }

    if not details.get("generate_activity_suggestions", False):
        return

    if not sources:
        itinerary["activity_suggestions"] = {
            "status": "insufficient_evidence",
            "days": [],
        }

        return

    try:
        suggestions = generate_activity_suggestions(
            trip=itinerary["trip"],
            itinerary=itinerary["itinerary"],
            sources=sources,
        )

    except ActivityPlannerError:
        itinerary["activity_suggestions"] = {
            "status": "unavailable",
            "days": [],
        }

        itinerary["limitations"].append(
            "Activity suggestions could not be generated."
        )

        return

    itinerary["activity_suggestions"] = suggestions

    if suggestions["status"] == "suggested":
        old_limitation = (
            "The itinerary is a planning outline. "
            "Activities have not been researched."
        )

        itinerary["limitations"] = [
            item
            for item in itinerary["limitations"]
            if item != old_limitation
        ]

        itinerary["limitations"].append(
            "Activity suggestions are based on search snippets and "
            "are not verified for availability, opening hours, "
            "prices, or travel time."
        )


def _add_currency_conversion(itinerary, details):
    try:
        result = async_to_sync(
            convert_currency_with_mcp
        )(
            amount=details["budget"],
            from_currency=details["currency"],
            to_currency=details["target_currency"],
        )

        # This catches a wrapper that accidentally returns None,
        # which we observed while testing the MCP client.
        if not isinstance(result, dict) or not result.get("ok"):
            raise CurrencyToolError(
                "The currency tool returned an invalid result."
            )

        itinerary["currency_conversion"] = result

    except CurrencyToolError:
        itinerary["currency_conversion"] = {
            "ok": False,
            "error": "Currency conversion is unavailable.",
        }

        itinerary["limitations"].append(
            "The requested currency conversion is unavailable."
        )

    except Exception as exc:
        logger.error(
            "Currency conversion failed: %s",
            type(exc).__name__,
        )

        itinerary["currency_conversion"] = {
            "ok": False,
            "error": "Currency conversion is unavailable.",
        }

        itinerary["limitations"].append(
            "The requested currency conversion is unavailable."
        )