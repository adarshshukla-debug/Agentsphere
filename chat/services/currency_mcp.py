import asyncio
import sys
from pathlib import Path
import json
from django.conf import settings
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class CurrencyToolError(Exception):
    """
    The currency MCP tool could not provide a result.
    """


async def _call_currency_tool(
    *,
    amount,
    from_currency,
    to_currency,
):
    """
    Start the local MCP server and call its currency tool.
    """

    server_path = (
        Path(settings.BASE_DIR)
        / "mcp_servers"
        / "currency_server.py"
    )

    server_parameters = StdioServerParameters(
        command=sys.executable,
        args=[str(server_path)],
    )

    async with stdio_client(server_parameters) as streams:
        read_stream, write_stream = streams

        async with ClientSession(
            read_stream,
            write_stream,
        ) as session:
            await session.initialize()

            result = await session.call_tool(
                "convert_currency",
                arguments={
                    "amount": str(amount),
                    "from_currency": from_currency,
                    "to_currency": to_currency,
                },
            )

            if result.isError:
                raise CurrencyToolError(
                    "The currency MCP tool failed."
                )

            data = result.structuredContent

# Fallback: parse JSON from MCP text content.
            if not isinstance(data, dict):
                for item in result.content:
                    if getattr(item, "type", None) == "text":
                        try:
                            parsed = json.loads(item.text)

                            if isinstance(parsed, dict):
                                data = parsed
                                break

                        except json.JSONDecodeError:
                            continue

            # Handle a nested result wrapper.
            if isinstance(data, dict) and isinstance(data.get("result"), dict):
                data = data["result"]

            if not isinstance(data, dict):
                raise CurrencyToolError(
                    "The currency MCP tool returned an invalid result."
                )

            print("Parsed MCP response:", data)

            if not data.get("ok"):
                raise CurrencyToolError(
                    "The currency conversion failed."
                )

            return data


async def convert_currency_with_mcp(
    *,
    amount,
    from_currency,
    to_currency,
):
    """
    Apply an overall timeout to the MCP call.
    """

    try:
        return await asyncio.wait_for(
            _call_currency_tool(
                amount=amount,
                from_currency=from_currency,
                to_currency=to_currency,
            ),
            timeout=20.0,
        )

    except asyncio.TimeoutError as exc:
        raise CurrencyToolError(
            "The currency MCP request timed out."
        ) from exc