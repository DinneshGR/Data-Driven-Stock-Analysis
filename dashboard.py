import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NSE Nifty 50 – Stock Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark-ish professional theme */
    .stApp { background-color: #0f1117; }
    section[data-testid="stSidebar"] { background-color: #161b27; }

    .metric-card {
        background: linear-gradient(135deg, #1e2535, #252d3d);
        border: 1px solid #2e3a4e;
        border-radius: 12px;
        padding: 18px 22px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }
    .metric-label { color: #7a8ea8; font-size: 0.78rem; font-weight: 600;
                    text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 4px; }
    .metric-value { color: #e8edf5; font-size: 1.65rem; font-weight: 700; }
    .metric-delta-green { color: #22c55e; font-size: 0.85rem; font-weight: 600; }
    .metric-delta-red   { color: #ef4444; font-size: 0.85rem; font-weight: 600; }

    .section-header {
        color: #c9d6e8;
        font-size: 1.1rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        padding: 6px 0 2px 0;
        border-bottom: 2px solid #2e3a4e;
        margin-bottom: 16px;
    }
    div[data-testid="stMetric"] { display: none; }   /* hide default metrics */
</style>
""", unsafe_allow_html=True)


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("E:/urban project/STOCK ANALAYSIS/output/merged_stock_data.csv", parse_dates=["date"])
    sec = pd.read_csv("E:/urban project/STOCK ANALAYSIS/Sector_data - Sheet1.csv")

    df["ticker"] = df["Source_File"].str.replace(".csv", "", regex=False)

    # Sector mapping
    sec["ticker"] = sec["Symbol"].str.split(": ").str[-1].str.strip()
    ticker_fix = {"BHARTIARTL": "AIRTEL", "TATACONSUM": "TATACONSUMER"}
    df["ticker_lookup"] = df["ticker"].replace(ticker_fix)
    sec_map = sec.set_index("ticker")[["sector", "COMPANY"]].to_dict("index")
    df["sector"] = df["ticker_lookup"].map(lambda t: sec_map.get(t, {}).get("sector", "OTHER"))
    df["company"] = df["ticker_lookup"].map(lambda t: sec_map.get(t, {}).get("COMPANY", t))

    df.sort_values(["ticker", "date"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

df = load_data()

# ── Derived metrics ───────────────────────────────────────────────────────────
@st.cache_data
def compute_metrics(df):
    # Daily returns per ticker
    df = df.copy()
    df["daily_ret"] = df.groupby("ticker")["close"].pct_change()

    # Yearly return = (last close - first close) / first close
    yr = (
        df.groupby("ticker")
        .apply(lambda g: (g["close"].iloc[-1] - g["close"].iloc[0]) / g["close"].iloc[0] * 100, include_groups=False)
        .reset_index(name="yearly_return")
    )
    yr = yr.merge(df[["ticker", "sector", "company"]].drop_duplicates("ticker"), on="ticker")

    # Volatility = std of daily returns
    vol = df.groupby("ticker")["daily_ret"].std().reset_index(name="volatility")

    # Average price & volume
    avg_price  = df.groupby("ticker")["close"].mean().reset_index(name="avg_price")
    avg_volume = df.groupby("ticker")["volume"].mean().reset_index(name="avg_volume")

    # Cumulative return per ticker per day
    df["cum_ret"] = df.groupby("ticker")["daily_ret"].transform(lambda x: (1 + x.fillna(0)).cumprod() - 1) * 100

    return df, yr, vol, avg_price, avg_volume

df, yr, vol, avg_price, avg_vol = compute_metrics(df)

top10  = yr.nlargest(10, "yearly_return")
bot10  = yr.nsmallest(10, "yearly_return")
green  = (yr["yearly_return"] > 0).sum()
red    = (yr["yearly_return"] <= 0).sum()
ovg_price  = avg_price["avg_price"].mean()
ovg_volume = avg_vol["avg_volume"].mean()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 NSE Nifty 50")
    st.markdown("**Stock Market Dashboard**")
    st.divider()

    page = st.radio(
        "Navigate",
        ["🏠 Market Summary",
         "📉 Volatility Analysis",
         "📈 Cumulative Returns",
         "🏭 Sector Performance",
         "🔗 Correlation Heatmap",
         "📅 Monthly Gainers & Losers"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(f"Data: Oct 2023 – Nov 2024  ·  {yr.shape[0]} stocks")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – Market Summary
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Market Summary":
    st.markdown("# 🏠 Market Summary")
    st.markdown("Overview of Nifty 50 stocks performance across the analysis period.")
    st.divider()

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    def metric_card(col, label, value, delta=None, delta_positive=True):
        delta_html = ""
        if delta is not None:
            cls = "metric-delta-green" if delta_positive else "metric-delta-red"
            delta_html = f'<div class="{cls}">{delta}</div>'
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {delta_html}
        </div>""", unsafe_allow_html=True)

    metric_card(c1, "Total Stocks", f"{len(yr)}")
    metric_card(c2, "🟢 Green Stocks", f"{green}", f"{green/len(yr)*100:.0f}% of total", True)
    metric_card(c3, "🔴 Red Stocks",   f"{red}",   f"{red/len(yr)*100:.0f}% of total",  False)
    metric_card(c4, "Avg Price (₹)",   f"₹{ovg_price:,.0f}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Top / Bottom tables
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown('<div class="section-header">🏆 Top 10 Green Stocks</div>', unsafe_allow_html=True)
        display_top = top10[["ticker", "company", "sector", "yearly_return"]].copy()
        display_top["yearly_return"] = display_top["yearly_return"].map(lambda x: f"+{x:.2f}%")
        display_top.columns = ["Ticker", "Company", "Sector", "Yearly Return"]
        display_top.index = range(1, 11)
        st.dataframe(display_top, use_container_width=True,
                     column_config={"Yearly Return": st.column_config.TextColumn()})

    with col_r:
        st.markdown('<div class="section-header">📉 Top 10 Loss Stocks</div>', unsafe_allow_html=True)
        display_bot = bot10[["ticker", "company", "sector", "yearly_return"]].copy()
        display_bot["yearly_return"] = display_bot["yearly_return"].map(lambda x: f"{x:.2f}%")
        display_bot.columns = ["Ticker", "Company", "Sector", "Yearly Return"]
        display_bot.index = range(1, 11)
        st.dataframe(display_bot, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Full bar chart – all stocks yearly return
    st.markdown('<div class="section-header">📊 All Stocks – Yearly Return (%)</div>', unsafe_allow_html=True)
    yr_sorted = yr.sort_values("yearly_return", ascending=True)
    colors = ["#22c55e" if x > 0 else "#ef4444" for x in yr_sorted["yearly_return"]]
    fig = go.Figure(go.Bar(
        x=yr_sorted["ticker"], y=yr_sorted["yearly_return"],
        marker_color=colors,
        text=yr_sorted["yearly_return"].map(lambda x: f"{x:+.1f}%"),
        textposition="outside", textfont=dict(size=9),
        hovertemplate="<b>%{x}</b><br>Return: %{y:.2f}%<extra></extra>"
    ))
    fig.update_layout(
        paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
        font=dict(color="#c9d6e8"),
        xaxis=dict(tickangle=45, gridcolor="#1e2535"),
        yaxis=dict(gridcolor="#1e2535", zeroline=True, zerolinecolor="#4a5568"),
        height=420, margin=dict(t=20, b=80),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – Volatility
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📉 Volatility Analysis":
    st.markdown("# 📉 Volatility Analysis")
    st.markdown("Standard deviation of daily returns — a measure of price risk over the analysis period.")
    st.divider()

    top_vol = vol.nlargest(10, "volatility").merge(yr[["ticker","company","sector","yearly_return"]], on="ticker")
    all_vol = vol.merge(yr[["ticker","company","sector","yearly_return"]], on="ticker").sort_values("volatility", ascending=False)

    # Top 10 bar chart
    st.markdown('<div class="section-header">🔝 Top 10 Most Volatile Stocks</div>', unsafe_allow_html=True)
    fig = px.bar(
        top_vol.sort_values("volatility"),
        x="volatility", y="ticker", orientation="h",
        color="volatility",
        color_continuous_scale=["#1e3a5f", "#3b82f6", "#f59e0b", "#ef4444"],
        text=top_vol.sort_values("volatility")["volatility"].map(lambda x: f"{x:.4f}"),
        labels={"volatility": "Volatility (Std Dev)", "ticker": "Stock"},
        hover_data={"company": True, "sector": True, "yearly_return": ":.2f"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        paper_bgcolor="#0f1117", plot_bgcolor="#1a2030",
        font=dict(color="#c9d6e8"), height=420,
        coloraxis_showscale=False,
        xaxis=dict(gridcolor="#2e3a4e"),
        yaxis=dict(gridcolor="#2e3a4e"),
        margin=dict(t=20, r=80),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Scatter: volatility vs return
    st.markdown('<div class="section-header">🎯 Volatility vs Yearly Return (Risk-Return Plot)</div>', unsafe_allow_html=True)
    fig2 = px.scatter(
        all_vol, x="volatility", y="yearly_return",
        text="ticker", color="sector",
        size_max=14,
        labels={"volatility": "Volatility (Std Dev)", "yearly_return": "Yearly Return (%)"},
        hover_data={"company": True},
    )
    fig2.update_traces(textposition="top center", textfont_size=9)
    fig2.add_hline(y=0, line_dash="dash", line_color="#4a5568")
    fig2.update_layout(
        paper_bgcolor="#0f1117", plot_bgcolor="#1a2030",
        font=dict(color="#c9d6e8"), height=480,
        legend=dict(bgcolor="#161b27", bordercolor="#2e3a4e", borderwidth=1, font_size=10),
        xaxis=dict(gridcolor="#2e3a4e"),
        yaxis=dict(gridcolor="#2e3a4e"),
        margin=dict(t=20),
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="section-header">📋 All Stocks – Volatility Table</div>', unsafe_allow_html=True)
    disp = all_vol[["ticker","company","sector","volatility","yearly_return"]].copy()
    disp.columns = ["Ticker","Company","Sector","Volatility","Yearly Return (%)"]
    disp["Volatility"] = disp["Volatility"].map(lambda x: f"{x:.5f}")
    disp["Yearly Return (%)"] = disp["Yearly Return (%)"].map(lambda x: f"{x:+.2f}%")
    disp.index = range(1, len(disp)+1)
    st.dataframe(disp, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – Cumulative Returns
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Cumulative Returns":
    st.markdown("# 📈 Cumulative Returns Over Time")
    st.markdown("Running performance from the start of the analysis period.")
    st.divider()

    top5_tickers = yr.nlargest(5, "yearly_return")["ticker"].tolist()

    col1, col2 = st.columns([3, 1])
    with col2:
        mode = st.radio("View", ["Top 5 Performers", "Custom Selection"])
        if mode == "Custom Selection":
            chosen = st.multiselect("Select stocks", sorted(df["ticker"].unique()), default=top5_tickers[:3], max_selections=10)
        else:
            chosen = top5_tickers

    plot_df = df[df["ticker"].isin(chosen)].copy()

    fig = go.Figure()
    palette = px.colors.qualitative.Vivid
    for i, tick in enumerate(chosen):
        sub = plot_df[plot_df["ticker"] == tick].sort_values("date")
        co  = yr[yr["ticker"] == tick]["company"].values[0] if not yr[yr["ticker"] == tick].empty else tick
        fig.add_trace(go.Scatter(
            x=sub["date"], y=sub["cum_ret"],
            name=f"{tick} ({co})",
            mode="lines",
            line=dict(width=2, color=palette[i % len(palette)]),
            hovertemplate=f"<b>{tick}</b><br>Date: %{{x|%b %d, %Y}}<br>Cumulative Return: %{{y:.2f}}%<extra></extra>"
        ))

    fig.add_hline(y=0, line_dash="dot", line_color="#4a5568", line_width=1)
    fig.update_layout(
        paper_bgcolor="#0f1117", plot_bgcolor="#1a2030",
        font=dict(color="#c9d6e8"), height=500,
        legend=dict(bgcolor="#161b27", bordercolor="#2e3a4e", borderwidth=1),
        xaxis=dict(gridcolor="#2e3a4e", title="Date"),
        yaxis=dict(gridcolor="#2e3a4e", title="Cumulative Return (%)", ticksuffix="%"),
        hovermode="x unified",
        margin=dict(t=20),
    )
    with col1:
        st.plotly_chart(fig, use_container_width=True)

    # Summary table
    st.markdown('<div class="section-header">📋 Performance Summary</div>', unsafe_allow_html=True)
    summary = yr[yr["ticker"].isin(chosen)][["ticker","company","sector","yearly_return"]].copy()
    summary["yearly_return"] = summary["yearly_return"].map(lambda x: f"{x:+.2f}%")
    summary.columns = ["Ticker","Company","Sector","Yearly Return"]
    summary.index = range(1, len(summary)+1)
    st.dataframe(summary, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 – Sector Performance
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🏭 Sector Performance":
    st.markdown("# 🏭 Sector-wise Performance")
    st.markdown("Average yearly return broken down by market sector.")
    st.divider()

    sec_perf = (
        yr.groupby("sector")["yearly_return"]
        .agg(["mean", "count", "std"])
        .reset_index()
        .rename(columns={"mean": "avg_return", "count": "num_stocks", "std": "std_return"})
        .sort_values("avg_return", ascending=True)
    )

    colors = ["#22c55e" if x > 0 else "#ef4444" for x in sec_perf["avg_return"]]

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown('<div class="section-header">📊 Average Yearly Return by Sector</div>', unsafe_allow_html=True)
        fig = go.Figure(go.Bar(
            x=sec_perf["avg_return"], y=sec_perf["sector"],
            orientation="h",
            marker_color=colors,
            text=sec_perf["avg_return"].map(lambda x: f"{x:+.1f}%"),
            textposition="outside",
            error_x=dict(type="data", array=sec_perf["std_return"], visible=True, color="#7a8ea8"),
            hovertemplate="<b>%{y}</b><br>Avg Return: %{x:.2f}%<extra></extra>"
        ))
        fig.update_layout(
            paper_bgcolor="#0f1117", plot_bgcolor="#1a2030",
            font=dict(color="#c9d6e8"), height=520,
            xaxis=dict(gridcolor="#2e3a4e", zeroline=True, zerolinecolor="#4a5568", ticksuffix="%"),
            yaxis=dict(gridcolor="#2e3a4e"),
            margin=dict(t=20, r=80),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">🥧 Sector Breakdown</div>', unsafe_allow_html=True)
        fig2 = px.pie(
            sec_perf, values="num_stocks", names="sector",
            color_discrete_sequence=px.colors.qualitative.Pastel,
            hole=0.4,
        )
        fig2.update_traces(textinfo="label+percent", textfont_size=10)
        fig2.update_layout(
            paper_bgcolor="#0f1117", font=dict(color="#c9d6e8"),
            height=340, margin=dict(t=20, b=20),
            showlegend=False,
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown('<div class="section-header">📋 Sector Table</div>', unsafe_allow_html=True)
        disp = sec_perf.sort_values("avg_return", ascending=False).copy()
        disp["avg_return"] = disp["avg_return"].map(lambda x: f"{x:+.2f}%")
        disp["std_return"] = disp["std_return"].map(lambda x: f"{x:.2f}%")
        disp.columns = ["Sector", "Avg Return", "# Stocks", "Std Dev"]
        disp.index = range(1, len(disp)+1)
        st.dataframe(disp, use_container_width=True, height=300)

    # Drill-down by sector
    st.markdown('<div class="section-header">🔍 Stock-level Returns by Sector</div>', unsafe_allow_html=True)
    selected_sector = st.selectbox("Choose a sector", sorted(yr["sector"].unique()))
    sec_stocks = yr[yr["sector"] == selected_sector].sort_values("yearly_return", ascending=True)
    colors2 = ["#22c55e" if x > 0 else "#ef4444" for x in sec_stocks["yearly_return"]]
    fig3 = go.Figure(go.Bar(
        x=sec_stocks["yearly_return"], y=sec_stocks["ticker"],
        orientation="h", marker_color=colors2,
        text=sec_stocks["yearly_return"].map(lambda x: f"{x:+.1f}%"),
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>%{x:.2f}%<extra></extra>"
    ))
    fig3.update_layout(
        paper_bgcolor="#0f1117", plot_bgcolor="#1a2030",
        font=dict(color="#c9d6e8"), height=max(250, len(sec_stocks)*45),
        xaxis=dict(gridcolor="#2e3a4e", zeroline=True, zerolinecolor="#4a5568", ticksuffix="%"),
        yaxis=dict(gridcolor="#2e3a4e"),
        margin=dict(t=10, r=80),
    )
    st.plotly_chart(fig3, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 – Correlation Heatmap
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔗 Correlation Heatmap":
    st.markdown("# 🔗 Stock Price Correlation")
    st.markdown("Correlation of daily closing prices across all Nifty 50 stocks.")
    st.divider()

    pivot = df.pivot_table(index="date", columns="ticker", values="close")
    corr  = pivot.corr()

    # Reorder by sector clustering
    ticker_sector = yr.set_index("ticker")["sector"].to_dict()
    ordered = sorted(corr.columns, key=lambda t: (ticker_sector.get(t, "ZZ"), t))
    corr = corr.loc[ordered, ordered]

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale=[
            [0.0,  "#1a0533"],
            [0.25, "#2d1b5e"],
            [0.5,  "#1e3a5f"],
            [0.75, "#1d6fa4"],
            [1.0,  "#22d3ee"],
        ],
        zmin=-1, zmax=1,
        text=np.round(corr.values, 2),
        hovertemplate="%{y} × %{x}<br>Correlation: %{z:.3f}<extra></extra>",
        colorbar=dict(
            title=dict(text="Correlation", font=dict(color="#c9d6e8")),
            tickfont=dict(color="#c9d6e8"),
            bgcolor="#161b27",
        )
    ))
    fig.update_layout(
        paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
        font=dict(color="#c9d6e8", size=9),
        height=700,
        xaxis=dict(tickangle=45),
        margin=dict(t=20, b=100),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Top correlated pairs
    st.markdown('<div class="section-header">🔝 Top 15 Most Correlated Pairs</div>', unsafe_allow_html=True)
    # Rename axes to avoid "ticker already exists" on reset_index
    corr_named = corr.copy()
    corr_named.index.name   = "Stock_A"
    corr_named.columns.name = "Stock_B"
    upper_mask = np.triu(np.ones(corr_named.shape), k=1).astype(bool)

    pairs = (
        corr_named.where(upper_mask)
        .stack()
        .reset_index()
    )
    pairs.columns = ["Stock A", "Stock B", "Correlation"]
    pairs = pairs.sort_values("Correlation", ascending=False).head(15)
    pairs["Correlation"] = pairs["Correlation"].map(lambda x: f"{x:.4f}")
    pairs.index = range(1, 16)
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("**Highest Positive Correlations**")
        st.dataframe(pairs, use_container_width=True)
    with col2:
        pairs2 = (
            corr_named.where(upper_mask)
            .stack()
            .reset_index()
        )
        pairs2.columns = ["Stock A", "Stock B", "Correlation"]
        pairs2 = pairs2.sort_values("Correlation", ascending=True).head(15)
        pairs2["Correlation"] = pairs2["Correlation"].map(lambda x: f"{x:.4f}")
        pairs2.index = range(1, 16)
        st.markdown("**Lowest / Negative Correlations**")
        st.dataframe(pairs2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 – Monthly Gainers & Losers
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📅 Monthly Gainers & Losers":
    st.markdown("# 📅 Monthly Top 5 Gainers & Losers")
    st.markdown("Monthly return for each stock, highlighting the best and worst performers each month.")
    st.divider()

    # Monthly return: (last close - first close) / first close per ticker per month
    monthly = (
        df.groupby(["ticker", "month"])
        .apply(lambda g: (g["close"].iloc[-1] - g["close"].iloc[0]) / g["close"].iloc[0] * 100, include_groups=False)
        .reset_index(name="monthly_return")
    )
    months = sorted(monthly["month"].unique())

    month_labels = {
        "2023-10": "Oct 2023", "2023-11": "Nov 2023", "2023-12": "Dec 2023",
        "2024-01": "Jan 2024", "2024-02": "Feb 2024", "2024-03": "Mar 2024",
        "2024-04": "Apr 2024", "2024-05": "May 2024", "2024-06": "Jun 2024",
        "2024-07": "Jul 2024", "2024-08": "Aug 2024", "2024-09": "Sep 2024",
        "2024-10": "Oct 2024", "2024-11": "Nov 2024",
    }

    # Month picker
    selected_month = st.select_slider(
        "Select Month",
        options=months,
        format_func=lambda m: month_labels.get(m, m),
    )

    m_data = monthly[monthly["month"] == selected_month]
    gainers = m_data.nlargest(5, "monthly_return")
    losers  = m_data.nsmallest(5, "monthly_return")

    col1, col2 = st.columns(2)

    def month_bar(data, title, color):
        data = data.sort_values("monthly_return", ascending=(color == "#ef4444"))
        fig = go.Figure(go.Bar(
            x=data["ticker"], y=data["monthly_return"],
            marker_color=color,
            text=data["monthly_return"].map(lambda x: f"{x:+.1f}%"),
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Return: %{y:.2f}%<extra></extra>"
        ))
        fig.update_layout(
            title=dict(text=title, font=dict(color="#c9d6e8", size=13)),
            paper_bgcolor="#0f1117", plot_bgcolor="#1a2030",
            font=dict(color="#c9d6e8"), height=320,
            xaxis=dict(gridcolor="#2e3a4e"),
            yaxis=dict(gridcolor="#2e3a4e", ticksuffix="%"),
            margin=dict(t=40, b=20),
            showlegend=False,
        )
        return fig

    with col1:
        st.plotly_chart(month_bar(gainers, f"🏆 Top 5 Gainers – {month_labels.get(selected_month,'')}", "#22c55e"),
                        use_container_width=True)
    with col2:
        st.plotly_chart(month_bar(losers, f"📉 Top 5 Losers – {month_labels.get(selected_month,'')}", "#ef4444"),
                        use_container_width=True)

    # Full 12-month grid overview
    st.divider()
    st.markdown('<div class="section-header">📅 Full Monthly Heatmap – All Stocks</div>', unsafe_allow_html=True)

    pivot_monthly = monthly.pivot_table(index="ticker", columns="month", values="monthly_return")
    pivot_monthly.columns = [month_labels.get(c, c) for c in pivot_monthly.columns]

    fig_heat = go.Figure(go.Heatmap(
        z=pivot_monthly.values,
        x=pivot_monthly.columns.tolist(),
        y=pivot_monthly.index.tolist(),
        colorscale=[
            [0.0, "#7f1d1d"], [0.35, "#ef4444"],
            [0.5, "#1a2030"],
            [0.65, "#22c55e"], [1.0, "#14532d"]
        ],
        zmid=0,
        hovertemplate="<b>%{y}</b><br>%{x}<br>Return: %{z:.2f}%<extra></extra>",
        colorbar=dict(
            title=dict(text="Return %", font=dict(color="#c9d6e8")),
            tickfont=dict(color="#c9d6e8"),
            bgcolor="#161b27",
        )
    ))
    fig_heat.update_layout(
        paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
        font=dict(color="#c9d6e8", size=9),
        height=900,
        xaxis=dict(side="top"),
        margin=dict(t=40, b=20, l=120),
    )
    st.plotly_chart(fig_heat, use_container_width=True)