import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from scipy.stats import t, norm
import plotly.graph_objects as go

st.set_page_config(page_title="SIIF VaR & CVaR Model", layout="wide")

st.title("Value at Risk (VaR) & CVaR Portfolio Engine")

# --- SIDEBAR INPUTS ---
st.sidebar.header("1. Model Configuration")

uploaded_file = st.sidebar.file_uploader("Upload Portfolio Weights (CSV or XLSX)", type=["csv", "xlsx"])

holding_period_days = st.sidebar.number_input(
    "Projection Horizon ($t$ trading days)", min_value=1, max_value=252, value=10, step=1
)

cash_weight = st.sidebar.number_input(
    "Cash Weight ($W_{cash}$)", min_value=0.0, max_value=1.0, value=0.0, step=0.05
)

# --- HELPER FUNCTIONS ---
@st.cache_data(ttl=3600)
def fetch_stock_data(tickers):
    """Fetches 5 years of daily close prices via yfinance."""
    data = yf.download(tickers, period="5y")["Close"]
    return data

def process_uploaded_weights(file):
    """Parses and validates uploaded weight file."""
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)
    
    # Normalize column names
    df.columns = [str(c).strip().title() for c in df.columns]
    if "Ticker" not in df.columns or "Weight" not in df.columns:
        st.error("Uploaded file must contain 'Ticker' and 'Weight' columns.")
        return None
    
    df["Ticker"] = df["Ticker"].astype(str).str.upper().str.strip()
    df["Weight"] = pd.to_numeric(df["Weight"], errors="coerce")
    df = df.dropna(subset=["Weight"])
    return df

if uploaded_file is not None:
    weights_df = process_uploaded_weights(uploaded_file)
    
    if weights_df is not None:
        raw_tickers = weights_df["Ticker"].tolist()
        raw_weights = weights_df["Weight"].values
        
        # Normalize weights including cash
        total_raw_weight = raw_weights.sum() + cash_weight
        normalized_weights = raw_weights / total_raw_weight
        normalized_cash = cash_weight / total_raw_weight

        st.subheader("1. Portfolio Asset Breakdown")
        summary_df = pd.DataFrame({
            "Ticker": raw_tickers + ["CASH"],
            "Normalized Weight": np.append(normalized_weights, normalized_cash)
        })
        st.dataframe(summary_df.style.format({"Normalized Weight": "{:.2%}"}), use_container_width=True)

        with st.spinner("Fetching 5 years of market data..."):
            price_data = fetch_stock_data(raw_tickers)

        # Compute Log Returns: log(P_t / P_{t-1})
        log_returns = np.log(price_data / price_data.shift(1)).dropna()

        # Align weights with downloaded columns
        portfolio_log_returns = log_returns[raw_tickers].dot(normalized_weights)
        
        # Loss vector L = -R
        loss_vector = -portfolio_log_returns

        # --- SUMMARY STATS & T-DIST FITTING ---
        st.subheader("2. Fitted $t$-Distribution & Model Parameters")
        
        # Empirical mean and scale (standard deviation)
        mu_emp = loss_vector.mean()
        sigma_emp = loss_vector.std()
        
        # MLE Fit for Student's t degrees of freedom
        df_mle, _, _ = t.fit(loss_vector)
        
        # Extended Conservative Adjustment (df_fitted = 0.75 * df_MLE)
        df_fitted = df_mle * 0.75

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Empirical Loss Mean ($\mu$)", f"{mu_emp:.4f}")
        col2.metric("Empirical Volatility ($\sigma$)", f"{sigma_emp:.4f}")
        col3.metric("MLE Degrees of Freedom", f"{df_mle:.2f}")
        col4.metric("Fitted DF ($df_{fitted} = 0.75 \cdot MLE$)", f"{df_fitted:.2f}")

        # Simulate 1,000 realizations for QQ plot and verification
        simulated_t = t.rvs(df=df_fitted, loc=mu_emp, scale=sigma_emp, size=1000)

        # Interactive Histogram
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(x=loss_vector, name="Empirical Losses", opacity=0.65, histnorm='probability density'))
        fig_hist.update_layout(title="Empirical Daily Loss Distribution ($L = -R$)", xaxis_title="Daily Loss", yaxis_title="Density")
        st.plotly_chart(fig_hist, use_container_width=True)

        # --- SHORT HORIZON VAR & CVAR ---
        st.subheader("3. 1-Day Daily Loss Metrics")
        
        # Empirical VaR & CVaR
        var_95_emp = np.percentile(loss_vector, 95)
        var_99_emp = np.percentile(loss_vector, 99)
        cvar_95_emp = loss_vector[loss_vector >= var_95_emp].mean()
        cvar_99_emp = loss_vector[loss_vector >= var_99_emp].mean()

        # Parametric (Fitted t) VaR & CVaR
        var_95_param = t.ppf(0.95, df=df_fitted, loc=mu_emp, scale=sigma_emp)
        var_99_param = t.ppf(0.99, df=df_fitted, loc=mu_emp, scale=sigma_emp)
        
        metrics_df = pd.DataFrame({
            "Metric": ["95% VaR", "95% CVaR", "99% VaR", "99% CVaR"],
            "Empirical": [var_95_emp, cvar_95_emp, var_99_emp, cvar_99_emp],
            "Parametric (Fitted $t$)": [var_95_param, np.nan, var_99_param, np.nan]
        })
        st.dataframe(metrics_df.style.format({"Empirical": "{:.4%}", "Parametric (Fitted $t$)": "{:.4%}"}), use_container_width=True)

        # --- LONGER HORIZON PROJECTION (Arithmetic Brownian Motion) ---
        st.subheader(f"4. Longer Horizon Loss Projection ({holding_period_days} Trading Days)")
        
        # Projection parameters: X_t ~ N(X_0 + mu*t, sigma^2 * t)
        X0 = loss_vector.iloc[-1]
        proj_mean = X0 + (mu_emp * holding_period_days)
        proj_sigma = sigma_emp * np.sqrt(holding_period_days)

        proj_var_95 = norm.ppf(0.95, loc=proj_mean, scale=proj_sigma)
        proj_var_99 = norm.ppf(0.99, loc=proj_mean, scale=proj_sigma)
        
        proj_cvar_95 = proj_mean + proj_sigma * (norm.pdf(norm.ppf(0.95)) / 0.05)
        proj_cvar_99 = proj_mean + proj_sigma * (norm.pdf(norm.ppf(0.99)) / 0.01)

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.metric("95% Horizon VaR", f"{proj_var_95:.2%}")
            st.metric("95% Horizon CVaR", f"{proj_cvar_95:.2%}")
        with p_col2:
            st.metric("99% Horizon VaR", f"{proj_var_99:.2%}")
            st.metric("99% Horizon CVaR", f"{proj_cvar_99:.2%}")

else:
    st.info("Upload a CSV or Excel file containing your portfolio tickers and weights to begin.")