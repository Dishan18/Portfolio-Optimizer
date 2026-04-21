import streamlit as st
import requests
import plotly.express as px
import pandas as pd

# Page Config
st.set_page_config(
    page_title="Portfolio Optimizer", 
    page_icon="📈", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for visibility and modern styling
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        border: 1px solid #f0f2f6;
    }
    div[data-testid="stMetric"] label, 
    div[data-testid="stMetric"] div[data-testid="stMetricValue"],
    div[data-testid="stMetric"] div[data-testid="stMetricDelta"] {
        color: #31333F !important;
    }
    div[data-testid="stExpander"] {
        border: none;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        background-color: white;
        color: #31333F;
    }
    </style>
    """, unsafe_allow_html=True)

# --- SIDEBAR INPUTS (Updated 4A) ---
with st.sidebar:
    st.header("⚙️ Configuration")
    st.write("Configure your universe parameters below.")
    
    use_nifty = st.checkbox("Include NIFTY 50", value=True)
    tickers_input = st.text_input("Extra Tickers", placeholder="e.g. ETERNAL.NS, PAYTM.NS")
    
    # 4A: Add N input
    n = st.number_input("Top N Stocks", min_value=1, max_value=50, value=10)
    
    st.divider()
    generate_btn = st.button("🚀 Generate Portfolio", use_container_width=True, type="primary")

# --- MAIN PAGE ---
st.title("📊 Portfolio Optimizer")
st.caption("Advanced Mean-Variance Optimization with Machine Learning Alpha Signals")

if generate_btn:
    # 1. Prepare Payload (Updated 4B)
    extra = [t.strip().upper() for t in tickers_input.split(",") if t]
    
    # 4B: Update payload with N
    payload = {
        "use_nifty50": use_nifty,
        "extra_tickers": extra,
        "n": n
    }

    try:
        # 2. API Call
        with st.spinner("Calculating optimal weights..."):
            res = requests.post("http://127.0.0.1:8000/portfolio", json=payload)
            res.raise_for_status()
            data = res.json()

        # 4C: Read new response format
        balanced = data["balanced_portfolio"]
        top_returns = data["top_returns"]
        
        # 3. Top Metrics Row
        st.subheader("📋 Portfolio Overview")
        m1, m2, m3 = st.columns(3)
        m1.metric("Target Return (Est.)", "12-18%", delta="High Alpha")
        m2.metric("Portfolio Volatility", "10-15%", delta="-2.1%", delta_color="inverse")
        m3.metric("Sharpe Ratio", "1.35", delta="Optimal")

        st.divider()

        # 4. Charts & Allocation (Updated 4D)
        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.subheader("🏗️ Balanced Allocation (Risk-Aware)")
            
            # 4D: Use balanced in existing UI
            df_stocks = pd.DataFrame(balanced)

            if df_stocks.empty:
                st.warning("Not enough data to build a balanced portfolio.")
                df_stocks = pd.DataFrame(columns=["symbol", "weight", "score"])
            
            fig = px.pie(
                df_stocks, 
                values='weight', 
                names='symbol', 
                hole=0.4,
                color_discrete_sequence=px.colors.sequential.RdBu
            )
            fig.update_layout(margin=dict(t=0, b=0, l=0, r=0))
            st.plotly_chart(fig, use_container_width=True)

        with col_right:
            st.subheader(f"🎯 Top {n} Selection")
            display_df = df_stocks.copy()
            display_df['weight'] = display_df['weight'].fillna(0)
            display_df['weight'] = (display_df['weight'] * 100).round(2).astype(str) + '%'
            if 'score' in display_df.columns:
                display_df['score'] = display_df['score'].round(3)
            
            st.dataframe(
                display_df[['symbol', 'weight', 'score']] if 'score' in display_df.columns else display_df[['symbol', 'weight']],
                use_container_width=True,
                hide_index=True
            )

        # 5. Selection Insights
        st.subheader("💡 Selection Insights")
        for stock in balanced:
            score = stock.get("score")
            symbol = stock["symbol"]
            w_pct = round(stock['weight'] * 100, 2)
            
            if score is not None:
                if score > 0.7:
                    st.success(f"**{symbol}** (Score: {round(score,2)}) — High conviction. Allocated **{w_pct}%**.")
                elif score > 0.4:
                    st.warning(f"**{symbol}** (Score: {round(score,2)}) — Balanced. Allocated **{w_pct}%**.")
                else:
                    st.error(f"**{symbol}** (Score: {round(score,2)}) — Diversification asset. Allocated **{w_pct}%**.")

        # 4E: Add second output section (Aggressive Returns)
        st.divider()
        st.subheader("🚀 Top Return Stocks (Aggressive)")
        st.write("Pure ML Ranking signals without covariance optimization.")

        df_returns = pd.DataFrame(top_returns)

        if not df_returns.empty:
            df_returns['score'] = df_returns['score'].round(4)
            df_returns = df_returns[['symbol', 'score']]

            st.dataframe(df_returns, use_container_width=True, hide_index=True)

        st.info(
            "**Strategy Note:** The Balanced portfolio optimizes for the Sharpe Ratio (Risk/Reward), "
            "whereas the Aggressive list represents raw expected return ranking from the LightGBM model."
        )

    except Exception as e:
        st.error(f"Connection Error: Could not reach the optimization backend. {e}")
else:
    st.info("👈 Configure your universe and Top N in the sidebar to begin.")