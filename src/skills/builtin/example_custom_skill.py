"""Example Custom Skill - Weather Information.

This is a template showing how to create custom skills for the agent.
Copy this file and modify it to create your own skills.

A skill provides actual capabilities (tools) the agent can use.
Unlike personality settings, skills add real functionality.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from ..base import BaseSkill, skill_function, ParameterSchema, ParameterType


class WeatherSkill(BaseSkill):
    """Weather information skill using Open-Meteo API (free, no API key needed).

    This skill demonstrates:
    - How to structure a skill class
    - Using @skill_function decorator
    - Making HTTP requests
    - Parameter handling
    - Error handling
    - Return formatting
    """

    def __init__(self, default_location: str = "New York"):
        """Initialize the skill.

        Args:
            default_location: Default city for weather queries
        """
        self._default_location = default_location
        self._geocoding_url = "https://geocoding-api.open-meteo.com/v1/search"
        self._weather_url = "https://api.open-meteo.com/v1/forecast"

    # =========================================================================
    # Required Properties
    # =========================================================================

    @property
    def name(self) -> str:
        """Skill name - used as prefix for tool names (e.g., weather.current)."""
        return "weather"

    @property
    def description(self) -> str:
        """Skill description - shown in help and documentation."""
        return "Get weather information for any location"

    @property
    def version(self) -> str:
        """Optional: Skill version."""
        return "1.0.0"

    # =========================================================================
    # Skill Functions (Tools)
    # =========================================================================

    @skill_function(description="Get current weather for a location")
    async def current(self, location: str = "") -> str:
        """Get current weather conditions.

        Args:
            location: City name (e.g., "London", "Tokyo", "New York")

        Returns:
            Current weather conditions as formatted text
        """
        location = location or self._default_location

        try:
            # Step 1: Geocode the location
            coords = await self._geocode(location)
            if not coords:
                return f"Could not find location: {location}"

            lat, lon, resolved_name = coords

            # Step 2: Get weather data
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(
                    self._weather_url,
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
                        "temperature_unit": "celsius",
                    },
                )
                response.raise_for_status()
                data = response.json()

            # Step 3: Format response
            current = data.get("current", {})
            temp = current.get("temperature_2m", "N/A")
            humidity = current.get("relative_humidity_2m", "N/A")
            wind = current.get("wind_speed_10m", "N/A")
            weather_code = current.get("weather_code", 0)
            condition = self._weather_code_to_text(weather_code)

            return (
                f"Weather in {resolved_name}:\n"
                f"- Condition: {condition}\n"
                f"- Temperature: {temp}°C\n"
                f"- Humidity: {humidity}%\n"
                f"- Wind: {wind} km/h"
            )

        except httpx.HTTPError as e:
            return f"Error fetching weather: {e}"
        except Exception as e:
            return f"Weather lookup failed: {e}"

    @skill_function(description="Get weather forecast for upcoming days")
    async def forecast(self, location: str = "", days: int = 3) -> str:
        """Get weather forecast.

        Args:
            location: City name
            days: Number of days to forecast (1-7)

        Returns:
            Weather forecast as formatted text
        """
        location = location or self._default_location
        days = max(1, min(days, 7))  # Clamp to 1-7

        try:
            coords = await self._geocode(location)
            if not coords:
                return f"Could not find location: {location}"

            lat, lon, resolved_name = coords

            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(
                    self._weather_url,
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "daily": "temperature_2m_max,temperature_2m_min,weather_code,precipitation_probability_max",
                        "temperature_unit": "celsius",
                        "forecast_days": days,
                    },
                )
                response.raise_for_status()
                data = response.json()

            daily = data.get("daily", {})
            dates = daily.get("time", [])
            max_temps = daily.get("temperature_2m_max", [])
            min_temps = daily.get("temperature_2m_min", [])
            weather_codes = daily.get("weather_code", [])
            precip_probs = daily.get("precipitation_probability_max", [])

            lines = [f"Forecast for {resolved_name}:"]
            for i in range(len(dates)):
                condition = self._weather_code_to_text(weather_codes[i] if i < len(weather_codes) else 0)
                high = max_temps[i] if i < len(max_temps) else "N/A"
                low = min_temps[i] if i < len(min_temps) else "N/A"
                precip = precip_probs[i] if i < len(precip_probs) else 0
                lines.append(f"- {dates[i]}: {condition}, {low}°C - {high}°C, {precip}% rain chance")

            return "\n".join(lines)

        except Exception as e:
            return f"Forecast lookup failed: {e}"

    @skill_function(
        description="Check if it will rain in a location",
        # Example of explicit parameter definition (optional)
        parameters=[
            ParameterSchema(
                name="location",
                type=ParameterType.STRING,
                description="City name to check",
                required=False,
            ),
        ],
    )
    async def will_rain(self, location: str = "") -> str:
        """Check rain probability for today.

        Args:
            location: City name

        Returns:
            Rain prediction
        """
        location = location or self._default_location

        try:
            coords = await self._geocode(location)
            if not coords:
                return f"Could not find location: {location}"

            lat, lon, resolved_name = coords

            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(
                    self._weather_url,
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "daily": "precipitation_probability_max",
                        "forecast_days": 1,
                    },
                )
                response.raise_for_status()
                data = response.json()

            precip_prob = data.get("daily", {}).get("precipitation_probability_max", [0])[0]

            if precip_prob >= 70:
                return f"Yes, high chance of rain in {resolved_name} today ({precip_prob}%). Bring an umbrella!"
            elif precip_prob >= 40:
                return f"Maybe, moderate chance of rain in {resolved_name} today ({precip_prob}%). Consider an umbrella."
            else:
                return f"Unlikely to rain in {resolved_name} today ({precip_prob}% chance)."

        except Exception as e:
            return f"Rain check failed: {e}"

    # =========================================================================
    # Helper Methods (not exposed as tools)
    # =========================================================================

    async def _geocode(self, location: str) -> tuple[float, float, str] | None:
        """Convert location name to coordinates.

        Returns:
            Tuple of (latitude, longitude, resolved_name) or None
        """
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                self._geocoding_url,
                params={"name": location, "count": 1},
            )
            response.raise_for_status()
            data = response.json()

        results = data.get("results", [])
        if not results:
            return None

        result = results[0]
        lat = result.get("latitude")
        lon = result.get("longitude")
        name = result.get("name", location)
        country = result.get("country", "")

        resolved_name = f"{name}, {country}" if country else name
        return lat, lon, resolved_name

    def _weather_code_to_text(self, code: int) -> str:
        """Convert WMO weather code to human-readable text."""
        codes = {
            0: "Clear sky",
            1: "Mainly clear",
            2: "Partly cloudy",
            3: "Overcast",
            45: "Foggy",
            48: "Depositing rime fog",
            51: "Light drizzle",
            53: "Moderate drizzle",
            55: "Dense drizzle",
            61: "Slight rain",
            63: "Moderate rain",
            65: "Heavy rain",
            71: "Slight snow",
            73: "Moderate snow",
            75: "Heavy snow",
            77: "Snow grains",
            80: "Slight rain showers",
            81: "Moderate rain showers",
            82: "Violent rain showers",
            85: "Slight snow showers",
            86: "Heavy snow showers",
            95: "Thunderstorm",
            96: "Thunderstorm with slight hail",
            99: "Thunderstorm with heavy hail",
        }
        return codes.get(code, f"Unknown ({code})")


# =============================================================================
# HOW TO REGISTER YOUR SKILL
# =============================================================================
#
# 1. Add import to src/skills/builtin/__init__.py:
#    from .example_custom_skill import WeatherSkill
#
# 2. Add to __all__ list:
#    __all__ = [..., "WeatherSkill"]
#
# 3. Register in src/cli/commands.py (in _run_telegram_bot function):
#    registry.register(WeatherSkill())
#
# That's it! The agent will now have weather.current, weather.forecast, and
# weather.will_rain tools available.
# =============================================================================
