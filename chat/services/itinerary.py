from datetime import timedelta
from decimal import Decimal, ROUND_HALF_UP


def _round_money(value):
    return value.quantize(
        Decimal("0.01"),
        rounding=ROUND_HALF_UP,
    )


def build_itinerary(prepared_trip):
    """
    Build an illustrative itinerary outline and budget allocation.

    Args:
        prepared_trip:
            A successful result from prepare_trip_with_graph().

    Returns:
        A dictionary containing the trip, daily outline, and
        illustrative budget allocation.
    """

    trip = prepared_trip["trip"]
    breakdown = prepared_trip["budget_breakdown"]

    start_date = trip["start_date"]
    trip_days = breakdown["trip_days"]

    # The prepared trip stores the date as an ISO string.
    from datetime import date

    start = date.fromisoformat(start_date)

    days = []

    for index in range(trip_days):
        current_date = start + timedelta(days=index)

        if trip_days == 1:
            plan = (
                "Plan activities and travel according to your "
                "arrival and departure schedule."
            )
        elif index == 0:
            plan = (
                "Arrival day: allow time for travel, check-in, "
                "and a flexible activity."
            )
        elif index == trip_days - 1:
            plan = (
                "Departure day: allow time for check-out and "
                "your return journey."
            )
        else:
            plan = (
                "Activity day: choose attractions and meals "
                "according to your interests and budget."
            )

        days.append(
            {
                "day": index + 1,
                "date": current_date.isoformat(),
                "plan": plan,
            }
        )

    budget = Decimal(trip["budget"])

    # Illustrative allocation percentages, not provider prices.
    transport = _round_money(budget * Decimal("0.35"))
    accommodation = _round_money(budget * Decimal("0.35"))
    meals = _round_money(budget * Decimal("0.20"))

    # Use the remainder so category totals equal the original budget.
    activities_and_buffer = (
        budget - transport - accommodation - meals
    )

    allocation_total = (
        transport
        + accommodation
        + meals
        + activities_and_buffer
    )

    return {
        "status": "ready",
        "trip": trip,
        "budget_breakdown": breakdown,
        "itinerary": days,
        "budget_allocation": {
            "type": "illustrative_allocation",
            "currency": trip["currency"],
            "transport": str(transport),
            "accommodation": str(accommodation),
            "meals": str(meals),
            "activities_and_buffer": str(
                activities_and_buffer
            ),
            "total": str(allocation_total),
            "within_budget": allocation_total <= budget,
        },
        "limitations": [
            (
                "The itinerary is a planning outline. "
                "Activities have not been researched."
            ),
            (
                "Budget categories are illustrative allocations, "
                "not flight, hotel, or activity prices."
            ),
            (
                "No availability, bookings, or payments have "
                "been verified."
            ),
        ],
    }