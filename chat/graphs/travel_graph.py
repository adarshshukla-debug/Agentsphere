from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from chat.services.travel import prepare_trip


class TravelState(TypedDict, total=False):
    """
    State for one travel preparation request.
    """

    details: dict[str, Any]

    result: dict[str, Any]

    route: Literal["missing", "ready"]


FOLLOW_UP_QUESTIONS = {
    "origin": "Where will you be traveling from?",
    "destination": "Where would you like to travel?",
    "start_date": "What is your trip start date?",
    "end_date": "What is your trip end date?",
    "travelers": "How many people are traveling?",
    "budget": "What is your total trip budget?",
    "currency": "What currency is your budget in?",
}


def check_trip_details(state: TravelState):
    """
    Check whether the required trip information is available.
    """

    result = prepare_trip(state["details"])

    if result["status"] == "needs_information":
        route = "missing"
    else:
        route = "ready"

    return {
        "result": result,
        "route": route,
    }


def choose_travel_route(
    state: TravelState,
) -> Literal["missing", "ready"]:
    return state["route"]


def ask_for_missing_information(state: TravelState):
    """
    Ask for the first missing field.
    """

    result = dict(state["result"])

    first_missing_field = result["missing_fields"][0]

    result["follow_up"] = FOLLOW_UP_QUESTIONS[
        first_missing_field
    ]

    return {
        "result": result,
    }


def return_prepared_trip(state: TravelState):
    """
    Return the prepared trip and budget breakdown.

    No external provider is called in this node.
    """

    return {
        "result": state["result"],
    }


def create_travel_graph():
    builder = StateGraph(TravelState)

    builder.add_node(
        "check_trip_details",
        check_trip_details,
    )

    builder.add_node(
        "ask_for_missing_information",
        ask_for_missing_information,
    )

    builder.add_node(
        "return_prepared_trip",
        return_prepared_trip,
    )

    builder.add_edge(
        START,
        "check_trip_details",
    )

    builder.add_conditional_edges(
        "check_trip_details",
        choose_travel_route,
        {
            "missing": "ask_for_missing_information",
            "ready": "return_prepared_trip",
        },
    )

    builder.add_edge(
        "ask_for_missing_information",
        END,
    )

    builder.add_edge(
        "return_prepared_trip",
        END,
    )

    return builder.compile()


travel_graph = create_travel_graph()


def prepare_trip_with_graph(details):
    """
    Run the travel graph and return its result.
    """

    state = travel_graph.invoke(
        {
            "details": details,
        }
    )

    return state["result"]