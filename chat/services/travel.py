from decimal import Decimal, ROUND_HALF_UP


REQUIRED_TRIP_FIELDS = [
    "origin",
    "destination",
    "start_date",
    "end_date",
    "travelers",
    "budget",
    "currency",
]


def money(value):
    """
    Format a Decimal as a two-decimal string.
    """

    return str(
        value.quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP,
        )
    )


def prepare_trip(details):
    """
    Identify missing trip fields or calculate a basic budget breakdown.

    The caller should validate field types and date order first.
    """

    missing_fields = [
        field
        for field in REQUIRED_TRIP_FIELDS
        if field not in details
    ]

    if missing_fields:
        return {
            "status": "needs_information",
            "missing_fields": missing_fields,
        }

    start_date = details["start_date"]
    end_date = details["end_date"]
    travelers = details["travelers"]
    budget = details["budget"]

    nights = (end_date - start_date).days
    trip_days = nights + 1

    budget_per_day = budget / Decimal(trip_days)
    budget_per_person = budget / Decimal(travelers)

    budget_per_person_per_day = (
        budget / Decimal(travelers * trip_days)
    )

    return {
        "status": "ready",
        "trip": {
            "origin": details["origin"],
            "destination": details["destination"],
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "travelers": travelers,
            "budget": money(budget),
            "currency": details["currency"],
        },
        "budget_breakdown": {
            "trip_days": trip_days,
            "nights": nights,
            "budget_per_day": money(budget_per_day),
            "budget_per_person": money(budget_per_person),
            "budget_per_person_per_day": money(
                budget_per_person_per_day
            ),
        },
    }