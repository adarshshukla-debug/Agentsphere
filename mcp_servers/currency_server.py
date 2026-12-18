import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

import httpx
from mcp.server.fastmcp import FastMCP


mcp = FastMCP("AgentSphere Currency Server")

FRANKFURTER_BASE_URL = "https://api.frankfurter.dev"


@mcp.tool()
def convert_currency(
    amount: str,
    from_currency: str,
    to_currency: str,
) -> dict:
    """
    Convert an amount using Frankfurter reference exchange rates.

    The amount must be a positive decimal string, for example "100.00".
    Currency codes must contain three letters, for example USD or INR.

    Returns a structured result with the rate, rate date, and source.
    """

    from_currency = from_currency.strip().upper()
    to_currency = to_currency.strip().upper()

    if not re.fullmatch(r"[A-Z]{3}", from_currency):
        return {
            "ok": False,
            "error": "Invalid source currency code.",
        }

    if not re.fullmatch(r"[A-Z]{3}", to_currency):
        return {
            "ok": False,
            "error": "Invalid target currency code.",
        }

    try:
        value = Decimal(amount)
    except (InvalidOperation, TypeError, ValueError):
        return {
            "ok": False,
            "error": "Amount must be a valid decimal number.",
        }

    if not value.is_finite() or value <= 0:
        return {
            "ok": False,
            "error": "Amount must be greater than zero.",
        }

    # No external rate is needed for the same currency.
    if from_currency == to_currency:
        return {
            "ok": True,
            "amount": str(value),
            "from_currency": from_currency,
            "to_currency": to_currency,
            "rate": "1",
            "rate_date": None,
            "converted_amount": str(
                value.quantize(
                    Decimal("0.01"),
                    rounding=ROUND_HALF_UP,
                )
            ),
            "source": "Same-currency conversion",
            "source_url": None,
            "rate_type": "identity",
        }

    url = (
        f"{FRANKFURTER_BASE_URL}/v2/rate/"
        f"{from_currency.lower()}/{to_currency.lower()}"
    )

    try:
        response = httpx.get(
            url,
            timeout=8.0,
            follow_redirects=False,
        )

        response.raise_for_status()
        data = response.json()

        rate = Decimal(str(data["rate"]))
        rate_date = data["date"]

        if not rate.is_finite() or rate <= 0:
            raise ValueError("Invalid rate")

        converted = (value * rate).quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP,
        )

    except (
        httpx.HTTPError,
        InvalidOperation,
        KeyError,
        TypeError,
        ValueError,
    ):
        return {
            "ok": False,
            "error": (
                "A reference exchange rate is unavailable "
                "for this currency pair."
            ),
        }

    return {
        "ok": True,
        "amount": str(value),
        "from_currency": from_currency,
        "to_currency": to_currency,
        "rate": str(rate),
        "rate_date": rate_date,
        "converted_amount": str(converted),
        "source": "Frankfurter",
        "source_url": url,
        "rate_type": "reference",
    }


if __name__ == "__main__":
    # stdio is used by the Django MCP client.
    mcp.run(transport="stdio")