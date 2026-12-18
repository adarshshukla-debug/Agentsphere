from datetime import date, datetime, timezone

import httpx


GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

SOURCE_URL = "https://open-meteo.com/"
REQUEST_TIMEOUT = 8.0


class WeatherError(Exception):
    """
    Weather data could not be retrieved or interpreted.
    """


def get_trip_weather(*, destination, start_date, end_date):
    """
    Retrieve a short weather forecast and match it to trip dates.

    Args:
        destination:
            A location name, for example "Goa".

        start_date:
            Python date object for the trip start.

        end_date:
            Python date object for the trip end.

    Returns:
        A dictionary describing forecast coverage and matching days.

    Raises:
        WeatherError when the provider cannot be used.
    """

    try:
        with httpx.Client(
            timeout=REQUEST_TIMEOUT,
            follow_redirects=False,
        ) as client:
            geocoding_response = client.get(
                GEOCODING_URL,
                params={
                    "name": destination,
                    "count": 1,
                    "language": "en",
                    "format": "json",
                },
            )

            geocoding_response.raise_for_status()
            geocoding_data = geocoding_response.json()

            locations = geocoding_data.get("results", [])

            if not locations:
                raise WeatherError(
                    "The destination could not be located."
                )

            location = locations[0]

            latitude = location["latitude"]
            longitude = location["longitude"]

            forecast_response = client.get(
                FORECAST_URL,
                params={
                    "latitude": latitude,
                    "longitude": longitude,
                    "daily": (
                        "temperature_2m_max,"
                        "temperature_2m_min,"
                        "precipitation_sum"
                    ),
                    "forecast_days": 7,
                    "timezone": "auto",
                },
            )

            forecast_response.raise_for_status()
            forecast_data = forecast_response.json()

    except WeatherError:
        raise

    except (
        httpx.HTTPError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise WeatherError(
            "Weather data is currently unavailable."
        ) from exc

    try:
        daily = forecast_data["daily"]

        dates = daily["time"]
        maximums = daily["temperature_2m_max"]
        minimums = daily["temperature_2m_min"]
        precipitation = daily["precipitation_sum"]

        if not (
            len(dates)
            == len(maximums)
            == len(minimums)
            == len(precipitation)
        ):
            raise ValueError("Weather arrays have different lengths.")

        matching_days = []

        for day, maximum, minimum, rain in zip(
            dates,
            maximums,
            minimums,
            precipitation,
        ):
            forecast_date = date.fromisoformat(day)

            if start_date <= forecast_date <= end_date:
                matching_days.append(
                    {
                        "date": day,
                        "temperature_max_c": maximum,
                        "temperature_min_c": minimum,
                        "precipitation_mm": rain,
                    }
                )

        requested_days = (end_date - start_date).days + 1

        if not matching_days:
            coverage = "unavailable"
        elif len(matching_days) < requested_days:
            coverage = "partial"
        else:
            coverage = "complete"

        return {
            "status": "available" if matching_days else "unavailable",
            "coverage": coverage,
            "location": {
                "name": location.get("name"),
                "region": location.get("admin1"),
                "country": location.get("country"),
                "latitude": latitude,
                "longitude": longitude,
            },
            "forecast_timezone": forecast_data.get("timezone"),
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "source": "Open-Meteo",
            "source_url": SOURCE_URL,
            "days": matching_days,
            "note": (
                "Forecasts cover only the dates returned by the "
                "provider and can change."
            ),
        }

    except (KeyError, TypeError, ValueError) as exc:
        raise WeatherError(
            "The weather provider returned an invalid response."
        ) from exc