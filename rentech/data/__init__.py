"""Data layer: fetching, cleaning, and normalizing market data."""

from .fetcher import DataFetcher, fetch_prices, clean_prices

__all__ = ["DataFetcher", "fetch_prices", "clean_prices"]
