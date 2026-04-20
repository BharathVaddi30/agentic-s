import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from agent import process_query, parse_stock_query

st.set_page_config(page_title="Stock Insights AI Agent", layout="centered")

st.title(" Stock Insights AI Agent")
st.write("Ask me about stock prices, fundamentals, history, or the latest news!")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("E.g., What is the price of TCS.NS?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing..."):
            try:
                response = process_query(prompt)
                st.markdown(response)
            except Exception as e:
                response = (
                    "I ran into an error while communicating with the language model. "
                    "Please verify that Ollama is running and the OLLAMA_MODEL is available, then try again."
                )
                st.error(f"Model error: {e}")
                st.markdown(response)
            
            if "chart" in prompt.lower() or "trend" in prompt.lower():
                st.info("Generating Chart Visualization...")
                ticker, period = parse_stock_query(prompt)
                if not ticker:
                    st.warning("I couldn't detect a stock ticker for charting. Try a query like: 'Show Tesla trend for 5 days'.")
                else:
                    try:
                        data = yf.Ticker(ticker).history(period=period)
                        chart_ticker = ticker

                        # Retry once with NSE suffix for plain symbols that might be Indian stocks.
                        if data.empty and "." not in ticker:
                            alt_ticker = f"{ticker}.NS"
                            alt_data = yf.Ticker(alt_ticker).history(period=period)
                            if not alt_data.empty:
                                data = alt_data
                                chart_ticker = alt_ticker

                        if data.empty:
                            st.warning(f"No historical data found for {ticker} with period {period}.")
                        else:
                            fig = go.Figure(
                                data=go.Scatter(x=data.index, y=data["Close"], mode="lines", name="Close Price")
                            )
                            fig.update_layout(
                                title=f"{chart_ticker} - Trend ({period})",
                                xaxis_title="Date",
                                yaxis_title="Close Price",
                            )
                            st.plotly_chart(fig, use_container_width=True)
                    except Exception:
                        st.error(f"Could not generate chart for {ticker}.")

    st.session_state.messages.append({"role": "assistant", "content": response})