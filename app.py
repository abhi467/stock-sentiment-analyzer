import streamlit as st
import yfinance as yf
import requests
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from transformers import pipeline
from datetime import datetime, timedelta
import time

# ─────────────────────────────────────────
#  Page Config
# ─────────────────────────────────────────
st.set_page_config(
    page_title="AI Stock Sentiment Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
#  Custom CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e1e2e, #2a2a3e);
        border-radius: 16px;
        padding: 1.2rem;
        text-align: center;
        border: 1px solid #333;
    }
    .sentiment-positive {
        background: linear-gradient(135deg, #0f4c2a, #1a7a40);
        border-radius: 12px;
        padding: 1rem;
        border-left: 4px solid #00ff88;
    }
    .sentiment-negative {
        background: linear-gradient(135deg, #4c0f0f, #7a1a1a);
        border-radius: 12px;
        padding: 1rem;
        border-left: 4px solid #ff4444;
    }
    .sentiment-neutral {
        background: linear-gradient(135deg, #2a2a2a, #3a3a3a);
        border-radius: 12px;
        padding: 1rem;
        border-left: 4px solid #aaa;
    }
    .news-card {
        background: #1e1e2e;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        border: 1px solid #2a2a3e;
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea, #764ba2);
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  Load FinBERT Model (cached)
# ─────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_finbert():
    return pipeline(
        "text-classification",
        model="ProsusAI/finbert",
        top_k=None
    )

# ─────────────────────────────────────────
#  Fetch News via NewsAPI
# ─────────────────────────────────────────
def fetch_news(query: str, api_key: str, days: int = 7, max_articles: int = 15):
    from_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    url = (
        f"https://newsapi.org/v2/everything"
        f"?q={query}&from={from_date}&sortBy=publishedAt"
        f"&language=en&pageSize={max_articles}&apiKey={api_key}"
    )
    try:
        r = requests.get(url, timeout=10)
        data = r.json()
        if data.get("status") == "ok":
            return data.get("articles", [])
        else:
            st.error(f"NewsAPI error: {data.get('message', 'Unknown error')}")
            return []
    except Exception as e:
        st.error(f"Network error: {e}")
        return []

# ─────────────────────────────────────────
#  Analyze Sentiment with FinBERT
# ─────────────────────────────────────────
def analyze_sentiment(texts: list, model):
    results = []
    for text in texts:
        truncated = text[:512]
        scores = model(truncated)[0]
        score_dict = {s["label"]: s["score"] for s in scores}
        label = max(score_dict, key=score_dict.get)
        confidence = score_dict[label]
        results.append({
            "label": label,
            "confidence": confidence,
            "positive": score_dict.get("positive", 0),
            "negative": score_dict.get("negative", 0),
            "neutral": score_dict.get("neutral", 0),
        })
    return results

# ─────────────────────────────────────────
#  Fetch Stock Data
# ─────────────────────────────────────────
def fetch_stock(ticker: str, period: str = "1mo"):
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period)
        info = stock.info
        return hist, info
    except Exception as e:
        st.error(f"Stock data error: {e}")
        return None, {}

# ─────────────────────────────────────────
#  Overall Sentiment Score
# ─────────────────────────────────────────
def compute_overall(sentiments: list):
    if not sentiments:
        return "neutral", 0
    pos = sum(s["positive"] for s in sentiments) / len(sentiments)
    neg = sum(s["negative"] for s in sentiments) / len(sentiments)
    neu = sum(s["neutral"] for s in sentiments) / len(sentiments)
    if pos > neg and pos > neu:
        return "positive", pos
    elif neg > pos and neg > neu:
        return "negative", neg
    else:
        return "neutral", neu

# ─────────────────────────────────────────
#  Emoji helpers
# ─────────────────────────────────────────
EMOJI = {"positive": "🟢", "negative": "🔴", "neutral": "⚪"}
COLOR = {"positive": "#00ff88", "negative": "#ff4444", "neutral": "#aaaaaa"}

# ─────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")

    POPULAR = {
        "Reliance Industries (RELIANCE.NS)": ("RELIANCE.NS", "Reliance Industries"),
        "TCS (TCS.NS)":                       ("TCS.NS",       "TCS"),
        "Infosys (INFY)":                     ("INFY",         "Infosys"),
        "HDFC Bank (HDFCBANK.NS)":            ("HDFCBANK.NS",  "HDFC Bank"),
        "Apple (AAPL)":                       ("AAPL",         "Apple"),
        "Tesla (TSLA)":                       ("TSLA",         "Tesla"),
        "Microsoft (MSFT)":                   ("MSFT",         "Microsoft"),
        "Custom":                             ("",             ""),
    }

    chosen = st.selectbox("📊 Select Stock", list(POPULAR.keys()))
    if chosen == "Custom":
        ticker_input  = st.text_input("Ticker Symbol (e.g. AAPL)", "AAPL")
        keyword_input = st.text_input("News Search Keyword", "Apple stock")
    else:
        ticker_input, keyword_input = POPULAR[chosen]

    st.markdown("---")
    api_key = st.text_input("🔑 NewsAPI Key", type="password",
                             help="Free key at newsapi.org")

    period_map = {"1 Week": "5d", "1 Month": "1mo", "3 Months": "3mo", "6 Months": "6mo"}
    period_label = st.selectbox("📅 Stock History", list(period_map.keys()), index=1)
    period = period_map[period_label]

    days_news = st.slider("📰 News from last N days", 1, 30, 7)
    max_art   = st.slider("🗞️ Max articles", 5, 20, 10)

    st.markdown("---")
    analyze_btn = st.button("🚀 Analyze Now", use_container_width=True, type="primary")

    st.markdown("---")
    st.markdown("**💡 How it works**")
    st.markdown("""
1. Fetches latest news via **NewsAPI**
2. Analyzes each headline using **FinBERT** (finance-tuned BERT)
3. Shows sentiment alongside **real stock price chart**
4. Gives overall buy/sell signal
    """)

# ─────────────────────────────────────────
#  MAIN PAGE
# ─────────────────────────────────────────
st.markdown('<p class="main-title">📈 AI Stock Sentiment Analyzer</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">FinBERT · NewsAPI · Yahoo Finance — Workshop Demo Project</p>', unsafe_allow_html=True)

if not analyze_btn:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**Step 1** — Select a stock from the sidebar")
    with col2:
        st.info("**Step 2** — Enter your free NewsAPI key")
    with col3:
        st.info("**Step 3** — Click **Analyze Now** 🚀")

    st.markdown("---")
    st.markdown("### 🧠 Architecture Overview")
    arch_col1, arch_col2, arch_col3, arch_col4 = st.columns(4)
    with arch_col1:
        st.markdown("**📰 NewsAPI**\n\nReal-time financial news headlines fetch karo")
    with arch_col2:
        st.markdown("**🤖 FinBERT**\n\nFinance-tuned BERT model for sentiment classification")
    with arch_col3:
        st.markdown("**📊 Yahoo Finance**\n\nLive stock OHLCV data yfinance se")
    with arch_col4:
        st.markdown("**📉 Plotly**\n\nInteractive candlestick + sentiment charts")
    st.stop()

# ── Validate inputs ────────────────────────────────────────────────────────────
if not ticker_input or not keyword_input:
    st.warning("Please enter ticker and keyword in the sidebar.")
    st.stop()

# ── Load Model ────────────────────────────────────────────────────────────────
with st.spinner("🤖 Loading FinBERT model (first time may take ~30 sec)..."):
    finbert = load_finbert()

st.success("✅ FinBERT loaded!")

# ── Fetch Stock Data ──────────────────────────────────────────────────────────
with st.spinner(f"📊 Fetching stock data for **{ticker_input}**..."):
    hist, info = fetch_stock(ticker_input, period)

if hist is None or hist.empty:
    st.error("Could not fetch stock data. Check the ticker symbol.")
    st.stop()

# ── Fetch News ────────────────────────────────────────────────────────────────
if not api_key:
    st.warning("⚠️ NewsAPI key not provided. Using sample demo headlines.")
    articles = [
        {"title": f"{keyword_input} reports strong quarterly earnings, beats estimates", "url": "#", "publishedAt": datetime.now().isoformat(), "source": {"name": "Demo"}},
        {"title": f"Investors bullish on {keyword_input} amid market rally",            "url": "#", "publishedAt": datetime.now().isoformat(), "source": {"name": "Demo"}},
        {"title": f"{keyword_input} faces regulatory scrutiny over recent acquisition", "url": "#", "publishedAt": datetime.now().isoformat(), "source": {"name": "Demo"}},
        {"title": f"Analysts downgrade {keyword_input} citing valuation concerns",      "url": "#", "publishedAt": datetime.now().isoformat(), "source": {"name": "Demo"}},
        {"title": f"{keyword_input} launches new product line, market reacts positively","url": "#", "publishedAt": datetime.now().isoformat(), "source": {"name": "Demo"}},
        {"title": f"Global uncertainty weighs on {keyword_input} stock price",           "url": "#", "publishedAt": datetime.now().isoformat(), "source": {"name": "Demo"}},
        {"title": f"{keyword_input} CEO confident about growth outlook for next quarter","url": "#", "publishedAt": datetime.now().isoformat(), "source": {"name": "Demo"}},
    ]
else:
    with st.spinner("📰 Fetching latest news..."):
        articles = fetch_news(keyword_input, api_key, days=days_news, max_articles=max_art)
    if not articles:
        st.error("No articles found. Check your API key or keyword.")
        st.stop()

# ── Sentiment Analysis ────────────────────────────────────────────────────────
headlines = [a["title"] for a in articles if a.get("title")]
with st.spinner(f"🧠 Analyzing {len(headlines)} headlines with FinBERT..."):
    sentiments = analyze_sentiment(headlines, finbert)

overall_label, overall_conf = compute_overall(sentiments)

# ── Top KPIs ──────────────────────────────────────────────────────────────────
current_price = hist["Close"].iloc[-1]
prev_price    = hist["Close"].iloc[-2] if len(hist) > 1 else current_price
price_change  = current_price - prev_price
pct_change    = (price_change / prev_price) * 100

pos_count = sum(1 for s in sentiments if s["label"] == "positive")
neg_count = sum(1 for s in sentiments if s["label"] == "negative")
neu_count = sum(1 for s in sentiments if s["label"] == "neutral")

st.markdown("---")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("💰 Current Price", f"${current_price:.2f}", f"{price_change:+.2f} ({pct_change:+.2f}%)")
k2.metric("🟢 Positive News", f"{pos_count}/{len(sentiments)}")
k3.metric("🔴 Negative News", f"{neg_count}/{len(sentiments)}")
k4.metric("⚪ Neutral News",  f"{neu_count}/{len(sentiments)}")
k5.metric("📊 Overall Sentiment", f"{EMOJI[overall_label]} {overall_label.capitalize()}")

st.markdown("---")

# ── Overall Signal Box ─────────────────────────────────────────────────────────
signal_css = overall_label
if overall_label == "positive":
    signal_text = "🚀 BULLISH — Market sentiment is positive. Analysts lean towards BUY."
    rec = "**Recommendation:** Consider monitoring for entry points."
elif overall_label == "negative":
    signal_text = "🔻 BEARISH — Market sentiment is negative. Caution advised."
    rec = "**Recommendation:** Watch for further downside risk."
else:
    signal_text = "⚖️ NEUTRAL — Mixed signals. No strong directional bias."
    rec = "**Recommendation:** Wait for clearer trend confirmation."

st.markdown(f"""
<div class="sentiment-{overall_label}" style="margin-bottom:1.5rem;">
    <h3 style="margin:0; color: {COLOR[overall_label]};">{signal_text}</h3>
    <p style="margin:0.4rem 0 0 0; color: #ccc;">{rec} &nbsp;|&nbsp; Confidence: <b>{overall_conf:.1%}</b></p>
    <p style="margin:0.3rem 0 0 0; color: #888; font-size:0.8rem;">⚠️ This is an educational demo. Not financial advice.</p>
</div>
""", unsafe_allow_html=True)

# ── Charts ────────────────────────────────────────────────────────────────────
col_chart, col_pie = st.columns([2, 1])

with col_chart:
    st.markdown("#### 🕯️ Stock Price Chart (Candlestick)")
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        subplot_titles=("Price", "Volume")
    )
    fig.add_trace(go.Candlestick(
        x=hist.index,
        open=hist["Open"], high=hist["High"],
        low=hist["Low"],   close=hist["Close"],
        name="OHLC",
        increasing_line_color="#00ff88",
        decreasing_line_color="#ff4444"
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=hist.index, y=hist["Volume"],
        name="Volume",
        marker_color="#667eea",
        opacity=0.6
    ), row=2, col=1)
    fig.update_layout(
        height=420,
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font=dict(color="#fff"),
        xaxis_rangeslider_visible=False,
        showlegend=False,
        margin=dict(l=10, r=10, t=30, b=10)
    )
    fig.update_xaxes(gridcolor="#1e1e2e")
    fig.update_yaxes(gridcolor="#1e1e2e")
    st.plotly_chart(fig, use_container_width=True)

with col_pie:
    st.markdown("#### 🥧 Sentiment Distribution")
    pie_fig = go.Figure(go.Pie(
        labels=["Positive", "Negative", "Neutral"],
        values=[pos_count, neg_count, neu_count],
        marker_colors=["#00ff88", "#ff4444", "#888888"],
        hole=0.5,
        textinfo="percent+label",
        textfont_size=13,
    ))
    pie_fig.update_layout(
        height=420,
        paper_bgcolor="#0e1117",
        font=dict(color="#fff"),
        showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10),
        annotations=[dict(text=f"{EMOJI[overall_label]}<br>{overall_label.upper()}",
                          x=0.5, y=0.5, font_size=14, showarrow=False,
                          font_color=COLOR[overall_label])]
    )
    st.plotly_chart(pie_fig, use_container_width=True)

# ── Sentiment Bar Chart ────────────────────────────────────────────────────────
st.markdown("#### 📰 Per-Headline Sentiment Breakdown")
df_sent = pd.DataFrame({
    "Headline": [h[:80] + "..." if len(h) > 80 else h for h in headlines],
    "Sentiment": [s["label"].capitalize() for s in sentiments],
    "Positive":  [round(s["positive"] * 100, 1) for s in sentiments],
    "Negative":  [round(s["negative"] * 100, 1) for s in sentiments],
    "Neutral":   [round(s["neutral"] * 100, 1) for s in sentiments],
    "Confidence":[round(s["confidence"] * 100, 1) for s in sentiments],
})

bar_fig = go.Figure()
bar_fig.add_trace(go.Bar(name="Positive", x=df_sent["Headline"], y=df_sent["Positive"], marker_color="#00ff88"))
bar_fig.add_trace(go.Bar(name="Negative", x=df_sent["Headline"], y=df_sent["Negative"], marker_color="#ff4444"))
bar_fig.add_trace(go.Bar(name="Neutral",  x=df_sent["Headline"], y=df_sent["Neutral"],  marker_color="#888888"))
bar_fig.update_layout(
    barmode="stack",
    height=380,
    paper_bgcolor="#0e1117",
    plot_bgcolor="#0e1117",
    font=dict(color="#fff"),
    xaxis=dict(tickangle=-30, gridcolor="#1e1e2e"),
    yaxis=dict(title="Score (%)", gridcolor="#1e1e2e"),
    margin=dict(l=10, r=10, t=10, b=120),
    legend=dict(orientation="h", yanchor="bottom", y=1.02)
)
st.plotly_chart(bar_fig, use_container_width=True)

# ── News Table ────────────────────────────────────────────────────────────────
st.markdown("#### 🗞️ News Headlines with Sentiment")
for i, (art, sent) in enumerate(zip(articles, sentiments)):
    label = sent["label"]
    emoji = EMOJI[label]
    title = art.get("title", "N/A")
    source = art.get("source", {}).get("name", "Unknown")
    pub = art.get("publishedAt", "")[:10]
    url  = art.get("url", "#")
    conf = sent["confidence"]

    st.markdown(f"""
    <div class="news-card">
        <span style="font-size:1.1rem;">{emoji}</span>
        <span style="color:{COLOR[label]}; font-weight:600; margin-left:0.4rem;">{label.upper()}</span>
        <span style="color:#888; font-size:0.8rem; margin-left:0.5rem;">({conf:.0%} confidence)</span>
        <span style="color:#666; font-size:0.75rem; float:right;">{source} · {pub}</span>
        <br>
        <a href="{url}" target="_blank" style="color:#ccc; text-decoration:none; font-size:0.95rem;">{title}</a>
    </div>
    """, unsafe_allow_html=True)

# ── Data Table ─────────────────────────────────────────────────────────────────
with st.expander("📋 Raw Sentiment Data Table"):
    st.dataframe(df_sent, use_container_width=True, hide_index=True)
    csv = df_sent.to_csv(index=False)
    st.download_button("⬇️ Download CSV", csv, f"{ticker_input}_sentiment.csv", "text/csv")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#555; font-size:0.85rem;">
    Built with ❤️ using <b>Streamlit</b> · <b>FinBERT</b> · <b>YFinance</b> · <b>NewsAPI</b> · <b>Plotly</b><br>
    ⚠️ Educational purposes only — not financial advice
</div>
""", unsafe_allow_html=True)
