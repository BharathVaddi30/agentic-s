import os
import re
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from tools import get_stock_price, get_historical_data, get_stock_fundamentals, get_stock_news

load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

if not OLLAMA_MODEL:
    raise ValueError(
        "No Ollama model configured. Set OLLAMA_MODEL in .env. "
        "Models that support tools: mistral, dolphin-mixtral, llama2. "
        "Use 'ollama pull <model>' to download."
    )


tools = [
    get_stock_price, 
    get_historical_data, 
    get_stock_fundamentals, 
    get_stock_news
]

SYSTEM_PROMPT = """You are a helpful Financial AI Assistant.
You help users get insights about stocks by fetching current prices, historical trends, fundamentals, and news.
Always use the provided tools to fetch real-time data from Yahoo Finance.
If a user asks about an Indian stock, ensure the ticker has the appropriate suffix (e.g., .NS for NSE, .BO for BSE).
Example: Infosys -> INFY.NS, Reliance -> RELIANCE.NS.
Summarize the data clearly for the user."""

COMMON_TICKERS = {
    "tcs": "TCS.NS",
    "infosys": "INFY.NS",
    "reliance": "RELIANCE.NS",
    "itc limited": "ITC.NS",
    "itc ltd": "ITC.NS",
    "itc": "ITC.NS",
    "hdfc": "HDFCBANK.NS",
    "hdfc bank": "HDFCBANK.NS",
    "icici": "ICICIBANK.NS",
    "icici bank": "ICICIBANK.NS",
    "wipro": "WIPRO.NS",
    "sbin": "SBIN.NS",
    "sbi": "SBIN.NS",
    "tesla": "TSLA",
    "apple": "AAPL",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "nvidia": "NVDA",
}


llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
)

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
)


def _extract_ai_text(response: dict) -> str:
    messages = response.get("messages", [])
    for message in reversed(messages):
        if getattr(message, "type", "") == "ai":
            content = getattr(message, "content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                text_parts = [part.get("text", "") for part in content if isinstance(part, dict)]
                combined = "\n".join(part for part in text_parts if part)
                if combined:
                    return combined
    return ""


def _extract_ticker(user_query: str) -> str | None:
    query = user_query.strip()
    lower = query.lower()

    # Prefer explicit known company mappings.
    for key, ticker in COMMON_TICKERS.items():
        if key in lower:
            return ticker

    # Detect explicit symbols like TCS, AAPL, TCS.NS, RELIANCE.BO.
    candidates = re.findall(r"\b[A-Za-z]{2,15}(?:\.(?:NS|BO))?\b", query)
    blocked = {
        "what", "is", "the", "price", "of", "show", "me", "get", "stock",
        "news", "trend", "chart", "history", "historical", "fundamentals", "for",
        "data", "days", "day",
        "give", "about", "tell", "latest", "please", "limited", "ltd", "company",
    }
    for token in candidates:
        token_upper = token.upper()
        if token.lower() in blocked:
            continue
        if token_upper.endswith(".NS") or token_upper.endswith(".BO"):
            return token_upper
        return token_upper

    return None


def _extract_history_period(user_query: str) -> str:
    lower = user_query.lower()

    # Parse explicit day/week/month/year mentions.
    match = re.search(r"(\d+)\s*(day|days|week|weeks|month|months|year|years)", lower)
    if match:
        value = int(match.group(1))
        unit = match.group(2)
        if "day" in unit:
            if value <= 1:
                return "1d"
            if value <= 5:
                return "5d"
            return "1mo"
        if "week" in unit:
            if value <= 1:
                return "5d"
            return "1mo"
        if "month" in unit:
            if value <= 1:
                return "1mo"
            if value <= 3:
                return "3mo"
            if value <= 6:
                return "6mo"
            return "1y"
        if "year" in unit:
            return "1y"

    # Heuristic keywords when no explicit number is provided.
    if "today" in lower:
        return "1d"
    if "week" in lower:
        return "5d"
    if "month" in lower:
        return "1mo"
    if "3 month" in lower:
        return "3mo"
    if "6 month" in lower:
        return "6mo"
    if "year" in lower:
        return "1y"

    return "1mo"


def parse_stock_query(user_query: str) -> tuple[str | None, str]:
    """Extract a best-effort ticker and history period from a natural language query."""
    return _extract_ticker(user_query), _extract_history_period(user_query)


def _direct_tool_fallback(user_query: str) -> str | None:
    """Handle common stock intents directly when the model does not issue tool calls."""
    lower = user_query.lower()
    ticker, period = parse_stock_query(user_query)
    if not ticker:
        return None

    if any(k in lower for k in ["price", "current", "quote", "trading"]):
        return get_stock_price.invoke({"ticker": ticker})
    if any(k in lower for k in ["fundamental", "pe", "eps", "market cap"]):
        return get_stock_fundamentals.invoke({"ticker": ticker})
    if any(k in lower for k in ["news", "headline"]):
        return get_stock_news.invoke({"ticker": ticker})
    if any(k in lower for k in ["history", "historical", "trend", "chart"]):
        return get_historical_data.invoke({"ticker": ticker, "period": period})

    return None


def process_query(user_query: str) -> str:
    """Passes the user query to the LangChain agent and returns the final text response."""
    direct_result = _direct_tool_fallback(user_query)
    if direct_result:
        return direct_result

    response = agent.invoke({"messages": [{"role": "user", "content": user_query}]})
    result = _extract_ai_text(response)

    # If the model replies with pseudo-code/tool instructions, fall back to direct tool execution.
    if result and any(text in result.lower() for text in ["get_stock_price", "use the", "function", "tool"]):
        fallback = _direct_tool_fallback(user_query)
        if fallback:
            return fallback

    if result:
        return result
    return "I couldn't generate a response. Please try again."