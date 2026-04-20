import yfinance as yf
from langchain.tools import tool
import pandas as pd


def _extract_news_fields(item: dict) -> tuple[str, str, str, str]:
    """Normalize Yahoo Finance news payloads across old/new formats."""
    content = item.get("content", {}) if isinstance(item, dict) else {}

    # Old format keys on root; new format keys under content/provider/canonicalUrl.
    headline = (
        item.get("title")
        or content.get("title")
        or content.get("summary")
        or "Headline unavailable"
    )
    source = (
        item.get("publisher")
        or content.get("provider", {}).get("displayName")
        or "Unknown source"
    )
    summary = (
        item.get("summary")
        or content.get("summary")
        or content.get("description")
        or ""
    )
    url = (
        item.get("link")
        or content.get("canonicalUrl", {}).get("url")
        or ""
    )

    return str(headline), str(source), str(summary), str(url)

@tool
def get_stock_price(ticker: str) -> str:
    """Fetch the current price and previous close for a given stock ticker."""
    try:
        stock = yf.Ticker(ticker)
        data = stock.fast_info
        current_price = data.get('lastPrice', 'N/A')
        prev_close = data.get('previousClose', 'N/A')
        return f"Ticker: {ticker}\nCurrent Price: {current_price}\nPrevious Close: {prev_close}"
    except Exception as e:
        return f"Error fetching price for {ticker}: {str(e)}"

@tool
def get_historical_data(ticker: str, period: str = "1mo") -> str:
    """Fetch historical Open, Close, High, Low data for a stock. Valid periods: 1d, 5d, 1mo, 3mo, 6mo, 1y."""
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period)
        if hist.empty:
            return f"No historical data found for {ticker}."
        summary = hist[['Open', 'High', 'Low', 'Close']].tail(5).to_string()
        return f"Recent historical data for {ticker} (Last 5 records):\n{summary}"
    except Exception as e:
        return f"Error fetching history for {ticker}: {str(e)}"

@tool
def get_stock_fundamentals(ticker: str) -> str:
    """Fetch PE Ratio, Market Cap, and EPS for a given stock ticker."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        pe_ratio = info.get('trailingPE', 'N/A')
        market_cap = info.get('marketCap', 'N/A')
        eps = info.get('trailingEps', 'N/A')
        return f"Fundamentals for {ticker}:\nPE Ratio: {pe_ratio}\nMarket Cap: {market_cap}\nEPS: {eps}"
    except Exception as e:
        return f"Error fetching fundamentals for {ticker}: {str(e)}"

@tool
def get_stock_news(ticker: str) -> str:
    """Fetch the latest stock-related news headlines, source, and summary."""
    try:
        stock = yf.Ticker(ticker)
        news = stock.news
        if not news:
            return f"No recent news found for {ticker}."
        
        news_str = f"Latest news for {ticker}:\n"
        added = 0
        for item in news:
            headline, source, summary, url = _extract_news_fields(item)

            # Skip empty/placeholder rows if payload is malformed.
            if not headline.strip() or headline.strip().lower() == "headline unavailable":
                continue

            news_str += f"- Headline: {headline}\n"
            news_str += f"  Source: {source}\n"
            if summary:
                news_str += f"  Summary: {summary[:220]}\n"
            if url:
                news_str += f"  Link: {url}\n"
            news_str += "\n"
            added += 1
            if added >= 3:
                break

        if added == 0:
            return f"No recent news found for {ticker}."

        return news_str
    except Exception as e:
        return f"Error fetching news for {ticker}: {str(e)}"