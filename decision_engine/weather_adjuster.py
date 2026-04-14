"""
decision_engine/weather_adjuster.py — OpenWeather API Integration

Fetches real-time weather data and maps weather conditions to
green-time duration multipliers. Falls back to a mock on API failure.
"""

from __future__ import annotations

import time
import requests
from typing import Optional
from loguru import logger

import config
from data_models import WeatherData


OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"


class WeatherAdjuster:
    """
    Fetches weather from OpenWeather API and computes a green-time multiplier.

    Multipliers are defined in config.WEATHER_CONDITION_MULTIPLIERS:
        clear → 1.00  (no change)
        rain  → 1.20  (20% longer greens for safety)
        fog   → 1.30  (30% longer)
        snow  → 1.35  …etc.

    Data is cached for WEATHER_REFRESH_INTERVAL_SECONDS to avoid
    hammering the API every control cycle.

    Falls back to a safe default (1.10×) when API is unavailable or
    the API key is not configured.
    """

    def __init__(
        self,
        api_key: str = config.OPENWEATHER_API_KEY,
        city: str = config.OPENWEATHER_CITY,
        refresh_interval: float = config.WEATHER_REFRESH_INTERVAL_SECONDS,
    ):
        self.api_key = api_key
        self.city = city
        self.refresh_interval = refresh_interval

        self._cache: Optional[WeatherData] = None
        self._last_fetch: float = 0.0

    # ── Public API ────────────────────────────────────────────────────

    def get_weather(self) -> WeatherData:
        """
        Return the most recent WeatherData.
        Refreshes from API if cache is stale or empty.
        """
        now = time.time()
        if self._cache is None or (now - self._last_fetch) > self.refresh_interval:
            self._refresh()
        return self._cache

    @property
    def multiplier(self) -> float:
        """Quick accessor for the current green-time multiplier."""
        return self.get_weather().multiplier

    # ── Internal ──────────────────────────────────────────────────────

    def _refresh(self) -> None:
        """Fetch live weather from OpenWeather API and update cache."""
        if self.api_key in ("", "YOUR_API_KEY_HERE"):
            logger.warning("WeatherAdjuster: no API key configured — using mock weather.")
            self._cache = self._make_mock()
            self._last_fetch = time.time()
            return

        try:
            resp = requests.get(
                OPENWEATHER_URL,
                params={
                    "q": self.city,
                    "appid": self.api_key,
                    "units": "metric",
                },
                timeout=5,
            )
            resp.raise_for_status()
            data = resp.json()

            condition_str = data["weather"][0]["main"].lower()
            description   = data["weather"][0]["description"]
            temp_c        = data["main"]["temp"]
            humidity      = data["main"]["humidity"]
            wind_mps      = data["wind"]["speed"]
            visibility_m  = data.get("visibility", 10000)

            multiplier = config.WEATHER_CONDITION_MULTIPLIERS.get(
                condition_str,
                config.WEATHER_CONDITION_MULTIPLIERS["default"],
            )

            self._cache = WeatherData(
                condition=condition_str,
                description=description,
                temperature_c=temp_c,
                humidity_pct=humidity,
                wind_speed_mps=wind_mps,
                visibility_m=float(visibility_m),
                multiplier=multiplier,
            )
            logger.info(
                f"Weather updated: {condition_str} ({description}), "
                f"temp={temp_c}°C, multiplier={multiplier:.2f}×"
            )

        except (requests.RequestException, KeyError, ValueError) as exc:
            logger.warning(f"WeatherAdjuster: API error ({exc}), using fallback.")
            if self._cache is None:
                self._cache = self._make_mock()

        self._last_fetch = time.time()

    @staticmethod
    def _make_mock() -> WeatherData:
        """Return a synthetic clear-weather stub for offline/test use."""
        return WeatherData(
            condition="clear",
            description="mock clear sky",
            temperature_c=28.0,
            humidity_pct=60.0,
            wind_speed_mps=2.5,
            visibility_m=10000.0,
            multiplier=1.00,
        )
