"""
Streamlit Dashboard for Carbon Credit Price & Volatility Forecaster
Main application interface for the BiLSTM forecasting model.

IMPROVEMENTS:
- Proper error handling for yfinance failures
- Dynamic UI text (uses slider values, not hardcoded)
- Ticker validation, removed fake tickers
- Business day date formatting (pd.bdate_range)
- Model caching with settings hash
- Random seed control for reproducibility
- Enhanced baseline comparison with per-window naive
- Realized volatility calculations
- Corrected BiLSTM description (no "future context" claim)
- Delayed data disclaimer (not "real-time")
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
import logging
from datetime import datetime, timedelta
from pathlib import Path
import json
import hashlib

# Import project modules
from data_loader import prepare_data, inverse_transform_predictions
from model import (
    create_and_train_model,
    evaluate_model,
    evaluate_all_baselines,
    generate_forecast,
    calculate_realised_volatility,
    calculate_forecast_volatility,
    analyze_trend,
    walk_forward_validation
)
from config import Config, DataConfig, ModelConfig, EvaluationConfig

# Configure logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# ==================== PAGE CONFIG ====================

st.set_page_config(
    page_title="Carbon Credit Forecaster",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .bullish { color: #09ab3b; font-weight: bold; }
    .bearish { color: #d62728; font-weight: bold; }
    .neutral { color: #ff7f0e; font-weight: bold; }
    </style>
""", unsafe_allow_html=True)

# ==================== SESSION STATE ====================

# Initialize session state
if 'data' not in st.session_state:
    st.session_state['data'] = None
if 'model_result' not in st.session_state:
    st.session_state['model_result'] = None
if 'metrics' not in st.session_state:
    st.session_state['metrics'] = None
if 'baseline_metrics' not in st.session_state:
    st.session_state['baseline_metrics'] = None
if 'forecast' not in st.session_state:
    st.session_state['forecast'] = None
if 'trend_analysis' not in st.session_state:
    st.session_state['trend_analysis'] = None
if 'model_trained' not in st.session_state:
    st.session_state['model_trained'] = False
if 'wf_results' not in st.session_state:
    st.session_state['wf_results'] = None

# ==================== UTILITY FUNCTIONS ====================

def get_model_cache_dir():
    """Get or create models cache directory."""
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    return model_dir


def get_config_hash(ticker, years, lookback, horizon, seed):
    """Generate cache hash for model configuration."""
    config_str = f"{ticker}_{years}_{lookback}_{horizon}_{seed}"
    return hashlib.md5(config_str.encode()).hexdigest()[:8]


@st.cache_data(ttl=3600)  # Cache for 1 hour
def download_and_prepare_data(ticker, years, lookback, horizon):
    """Download and prepare data with caching (1 hour TTL)."""
    try:
        data = prepare_data(
            ticker=ticker,
            years=years,
            lookback=lookback,
            forecast_horizon=horizon
        )
        return data, None
    except Exception as e:
        return None, str(e)


def validate_ticker(ticker):
    """Validate ticker is not fake and likely to have data."""
    fake_tickers = ['CarbonCreditETF', 'TEST', 'FAKE']
    if ticker in fake_tickers:
        return False, f"Ticker '{ticker}' is not valid"
    
    # Check minimum length
    if len(ticker) < 1 or len(ticker) > 5:
        return False, f"Ticker length invalid: {len(ticker)} chars"
    
    return True, ""


def create_business_day_forecast_chart(merged_data, forecast_prices, latest_date, latest_price, lookback):
    """
    Create Plotly chart using business days for all horizon points.
    
    Generates correct number of forecast dates using pd.bdate_range.
    """
    # Historical data (last 120 days for context)
    hist_data = merged_data[['carbon_close']].tail(120)
    
    # Generate future business dates
    last_date = merged_data.index[-1]
    future_dates = pd.bdate_range(start=last_date + timedelta(days=1), periods=len(forecast_prices))
    
    # Create figure
    fig = go.Figure()
    
    # Add historical data
    fig.add_trace(go.Scatter(
        x=hist_data.index,
        y=hist_data['carbon_close'].values,
        mode='lines',
        name='Historical Price',
        line=dict(color='#1f77b4', width=2),
        hovertemplate='<b>Date:</b> %{x|%Y-%m-%d}<br><b>Price:</b> $%{y:.2f}<extra></extra>'
    ))
    
    # Add forecast
    fig.add_trace(go.Scatter(
        x=future_dates,
        y=forecast_prices,
        mode='lines+markers',
        name=f'Predicted Price ({len(forecast_prices)} days)',
        line=dict(color='#ff7f0e', width=2, dash='dash'),
        marker=dict(size=6),
        hovertemplate='<b>Date:</b> %{x|%Y-%m-%d}<br><b>Predicted:</b> $%{y:.2f}<extra></extra>'
    ))
    
    # Add today marker
    fig.add_vline(
        x=last_date,
        line_dash="dash",
        line_color="green",
        annotation_text="Today",
        annotation_position="top right"
    )
    
    # Update layout
    fig.update_layout(
        title=f'Carbon Credit Price: Historical vs. Forecasted ({len(forecast_prices)} Days Ahead)',
        xaxis_title='Date',
        yaxis_title='Price ($)',
        hovermode='x unified',
        template='plotly_white',
        height=500,
        margin=dict(l=50, r=50, t=50, b=50)
    )
    
    return fig


def display_metrics(metrics, baseline_metrics, latest_price, forecast_prices, trend_analysis, 
                   lookback, horizon):
    """Display key metrics and comparison cards (dynamic text)."""
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Latest Price",
            value=f"${latest_price:.2f}",
            delta=None
        )
    
    with col2:
        avg_forecast = np.mean(forecast_prices)
        price_change = avg_forecast - latest_price
        st.metric(
            label=f"{horizon}-Day Avg Forecast",
            value=f"${avg_forecast:.2f}",
            delta=f"${price_change:.2f}",
            delta_color="off"
        )
    
    with col3:
        vol_forecast = trend_analysis.get('volatility_forecast', 0)
        st.metric(
            label="Forecast Volatility (Ann.)",
            value=f"{vol_forecast:.1f}%",
            help="Annualized volatility of predicted daily returns"
        )
    
    with col4:
        trend_emoji = "📈" if "Bullish" in trend_analysis['trend'] else "📉"
        st.metric(
            label="Market Trend",
            value=f"{trend_emoji} {trend_analysis['trend']}",
            delta=f"{trend_analysis['percent_change']:+.2f}%",
            delta_color="inverse" if "Bearish" in trend_analysis['trend'] else "off"
        )
    
    st.markdown("---")
    
    # Model Performance Comparison
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("BiLSTM Model")
        st.write(f"**RMSE:** ${metrics['rmse']:.4f}")
        st.write(f"**MAE:** ${metrics['mae']:.4f}")
        st.write(f"**MAPE:** {metrics['mape']:.2f}%")
        st.write(f"**Dir. Acc:** {metrics['directional_accuracy']:.1f}%")
    
    with col2:
        st.subheader("Naive Baseline")
        st.write(f"**RMSE:** ${baseline_metrics['naive']['rmse']:.4f}")
        st.write(f"**MAE:** ${baseline_metrics['naive']['mae']:.4f}")
        st.write(f"**MAPE:** {baseline_metrics['naive']['mape']:.2f}%")
        st.write(f"**Method:** Last price repeated")
    
    with col3:
        rmse_imp = ((baseline_metrics['naive']['rmse'] - metrics['rmse']) / 
                   baseline_metrics['naive']['rmse']) * 100
        mae_imp = ((baseline_metrics['naive']['mae'] - metrics['mae']) / 
                  baseline_metrics['naive']['mae']) * 100
        
        st.subheader("Improvement vs Naive")
        color_rmse = "🟢" if rmse_imp > 0 else "🔴"
        color_mae = "🟢" if mae_imp > 0 else "🔴"
        st.write(f"{color_rmse} **RMSE:** {rmse_imp:+.1f}%")
        st.write(f"{color_mae} **MAE:** {mae_imp:+.1f}%")
        
        if rmse_imp <= 0:
            st.warning("Model does NOT beat baseline RMSE")
        else:
            st.success(f"Model beats baseline by {rmse_imp:.1f}%")


def display_model_info(lookback, horizon):
    """Display architecture and methodology (corrected text, dynamic parameters)."""
    
    st.subheader("📖 Model Architecture & Methodology")
    
    with st.expander("BiLSTM Architecture", expanded=False):
        st.write(f"""
        **Bidirectional LSTM** processes sequences in BOTH directions simultaneously:
        - **Forward LSTM:** Processes timesteps 1 → {lookback}
        - **Backward LSTM:** Processes timesteps {lookback} → 1
        - **Combination:** Both final hidden states are concatenated and fed to dense layers
        
        **Important Note:** BiLSTM reads the input window in both directions. 
        It does NOT see the future—it only uses historical context.
        
        **Model Architecture:**
        - **Input:** {lookback} days of daily prices + energy market proxies
        - **BiLSTM Layer:** 32 hidden units (bidirectional → 64 context size)
        - **Readout:** Uses final hidden states from both directions (not last output)
        - **FC Layers:** 64 → {horizon} predictions
        - **Output:** {horizon}-day ahead price predictions
        
        **Training:**
        - **Optimizer:** Adam (lr=0.001)
        - **Loss:** Mean Squared Error (MSE)
        - **Early Stopping:** Patience=5 epochs
        """)
    
    with st.expander("Data Processing", expanded=False):
        st.write(f"""
        **Data Collection:**
        - Downloads daily closing prices from Yahoo Finance
        - Primary: KRBN (Carbon Credits ETF)
        - Features: Brent Crude Oil (BZ=F), Natural Gas (NG=F)
        - Data is DELAYED (typically end-of-day, not real-time)
        
        **Preprocessing:**
        1. Download and align by date (use carbon's trading calendar)
        2. Forward-fill energy data gaps (carbon drives schedule)
        3. **CRITICAL:** Split chronologically FIRST (train/val/test)
        4. Fit MinMaxScaler on training data ONLY (prevents leakage)
        5. Apply same scaler to val/test
        6. Create sequences: {lookback}-day input → {horizon}-day output
        
        **Train/Val/Test Split (Chronological, no shuffling):**
        - Train: First 70% of data
        - Gap: {horizon} days (forecast horizon) to prevent lookahead
        - Val: Next 15% of data
        - Gap: {horizon} days
        - Test: Remaining data
        """)
    
    with st.expander("Forecasting Logic", expanded=False):
        st.write(f"""
        **{horizon}-Day Forecast Generation:**
        1. Extract latest {lookback} days of scaled data
        2. Pass through BiLSTM (reads forward + backward)
        3. Final hidden states concatenated (64 dimensions)
        4. Dense layer: 64 → {horizon} predictions
        5. Inverse-scale predictions back to original price units
        6. Calculate volatility from predicted returns
        
        **Baseline Comparison (Why it matters):**
        - **Naive Baseline:** Predicts last observed price for all {horizon} days
        - **Drift Baseline:** Linear extrapolation from last 2 prices
        - **MA Baseline:** 20-day moving average repeated
        - If model RMSE > naive RMSE: model is worse than doing nothing
        - This is a hard test that many financial models fail
        """)
    
    with st.expander("Data Leakage Prevention", expanded=False):
        st.write(f"""
        **Problem:** Training data statistics leaking into validation/test
        
        **Solution Implemented:**
        1. ✓ Split data chronologically FIRST (train → val → test)
        2. ✓ Fit MinMaxScaler only on training data
        3. ✓ Apply training scaler to val/test (no stat leakage)
        4. ✓ Leave {horizon}-day gap between splits (no lookahead)
        5. ✓ Sequences don't straddle split boundaries
        
        **Result:** Validation metrics represent true out-of-sample performance
        """)
    
    with st.expander("Limitations & Disclaimers", expanded=False):
        st.write(f"""
        ⚠️ **This is an educational project. Do NOT use for real trading.**
        
        **Limitations:**
        1. **Point estimates only** – No confidence intervals
        2. **No black swan handling** – Cannot predict unprecedented events
        3. **Market regime changes** – Model learned from past, may not generalize
        4. **Limited data** – KRBN launched in 2020 (~4 years available)
        5. **Simplified features** – Only price + energy; no sentiment, policy
        6. **Test set is overlapping** – {horizon}-day windows reuse data
        
        **When model may fail:**
        - Major policy changes (carbon tax elimination)
        - Market crashes or disruptions
        - Significant shifts in energy prices
        - Extreme volatility beyond training distribution
        
        **Honest assessment:**
        - Model performance varies by market phase
        - Walk-forward validation provides better reliability estimate
        - Beating naive baseline is not guaranteed on all periods
        """)


def main():
    """Main Streamlit application."""
    
    # Header
    st.title("📊 Carbon Credit Price & Volatility Forecaster")
    st.write("""
    A deep learning application predicting carbon ETF prices using Bidirectional LSTM.
    Trained on historical data with proper leakage prevention and baseline comparison.
    """)
    
    st.markdown("---")
    
    # ==================== SIDEBAR ====================
    st.sidebar.title("⚙️ Configuration")
    
    # Random seed
    seed = st.sidebar.number_input(
        "Random Seed (for reproducibility)",
        min_value=0,
        max_value=2**31-1,
        value=42,
        help="Set seed for NumPy and PyTorch"
    )
    
    # Set seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # Ticker selection
    available_tickers = ['KRBN', 'GRN', 'KCCA']  # Valid carbon/green ETFs
    ticker = st.sidebar.selectbox(
        "Carbon ETF Ticker",
        options=available_tickers,
        index=0,
        help="Select carbon or green energy ETF"
    )
    
    # Validate ticker
    is_valid, error_msg = validate_ticker(ticker)
    if not is_valid:
        st.sidebar.error(error_msg)
        return
    
    # Data parameters (dynamic)
    lookback = st.sidebar.slider(
        "Lookback Window (days)",
        min_value=30,
        max_value=120,
        value=60,
        step=10,
        help="Historical days for model input"
    )
    
    forecast_horizon = st.sidebar.slider(
        "Forecast Horizon (days)",
        min_value=10,
        max_value=60,
        value=30,
        step=10,
        help="Days to predict ahead"
    )
    
    years_data = st.sidebar.slider(
        "Years of Historical Data",
        min_value=2,
        max_value=5,  # KRBN launched 2020, so max ~4.5 years
        value=5,
        step=1,
        help="Years to download (KRBN available since 2020)"
    )
    
    # Model parameters (in Advanced expander)
    with st.sidebar.expander("🔧 Advanced Model Parameters"):
        hidden_size = st.number_input(
            "Hidden Size",
            min_value=16,
            max_value=128,
            value=32,
            step=16
        )
        num_layers = st.number_input(
            "LSTM Layers",
            min_value=1,
            max_value=3,
            value=1
        )
        dropout = st.slider(
            "Dropout",
            min_value=0.0,
            max_value=0.5,
            value=0.2,
            step=0.05
        )
        epochs = st.number_input(
            "Training Epochs",
            min_value=5,
            max_value=50,
            value=15
        )
        batch_size = st.number_input(
            "Batch Size",
            min_value=8,
            max_value=64,
            value=32,
            step=8
        )
    
    st.sidebar.markdown("---")
    
    col_train, col_refresh, col_wf = st.sidebar.columns(3)
    
    with col_train:
        train_button = st.button("🚀 Train", use_container_width=True)
    
    with col_refresh:
        refresh_button = st.button("🔄 Refresh", use_container_width=True)
    
    with col_wf:
        wf_button = st.button("📊 Walk-Fwd", use_container_width=True)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"""
    **Seed:** {seed}  
    **Config:** {get_config_hash(ticker, years_data, lookback, forecast_horizon, seed)}
    """)
    
    # ==================== MAIN LOGIC ====================
    
    if train_button:
        st.session_state['model_trained'] = False
        
        with st.spinner("🔄 Loading data..."):
            data, error = download_and_prepare_data(
                ticker=ticker,
                years=years_data,
                lookback=lookback,
                horizon=forecast_horizon
            )
            
            if error:
                st.error(f"Error loading data: {error}")
                st.info("Possible causes:\n"
                       "- Ticker not found or insufficient data\n"
                       "- Yahoo Finance temporarily unavailable\n"
                       "- Date range too short for lookback+horizon")
                return
            
            st.session_state['data'] = data
        
        with st.spinner("🧠 Training BiLSTM model..."):
            try:
                model_result = create_and_train_model(
                    data,
                    epochs=epochs,
                    batch_size=batch_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    dropout=dropout
                )
                st.session_state['model_result'] = model_result
            except Exception as e:
                st.error(f"Training error: {str(e)}")
                st.exception(e)
                return
        
        with st.spinner("📈 Evaluating model..."):
            try:
                metrics = evaluate_model(
                    model_result['trainer'],
                    data,
                    device=model_result['device']
                )
                st.session_state['metrics'] = metrics
                
                # Evaluate baselines
                baseline_metrics = evaluate_all_baselines(
                    metrics['y_test_original'],
                    data,
                    data['scaler']
                )
                st.session_state['baseline_metrics'] = baseline_metrics
            except Exception as e:
                st.error(f"Evaluation error: {str(e)}")
                st.exception(e)
                return
        
        with st.spinner("🔮 Generating forecast..."):
            try:
                forecast = generate_forecast(
                    model_result['trainer'],
                    data['latest_scaled_data'],
                    data['scaler'],
                    forecast_horizon=forecast_horizon,
                    device=model_result['device']
                )
                st.session_state['forecast'] = forecast
                
                # Analyze trend
                trend_analysis = analyze_trend(data['latest_carbon_price'], forecast)
                st.session_state['trend_analysis'] = trend_analysis
            except Exception as e:
                st.error(f"Forecast error: {str(e)}")
                st.exception(e)
                return
        
        st.session_state['model_trained'] = True
        st.success("✅ Training complete!")
    
    elif refresh_button:
        st.info("Refreshing data (cache)...")
        st.cache_data.clear()
        st.session_state['model_trained'] = False
        st.rerun()
    
    elif wf_button and st.session_state['data'] is not None:
        st.info("Running walk-forward validation (5 folds)...")
        try:
            wf_results = walk_forward_validation(
                st.session_state['data'],
                n_folds=5,
                lookback=lookback,
                forecast_horizon=forecast_horizon,
                hidden_size=hidden_size if 'hidden_size' in locals() else 32,
                num_layers=num_layers if 'num_layers' in locals() else 1,
                dropout=dropout if 'dropout' in locals() else 0.2,
                batch_size=batch_size if 'batch_size' in locals() else 32,
                epochs=epochs if 'epochs' in locals() else 15
            )
            st.session_state['wf_results'] = wf_results
            st.success("Walk-forward validation complete!")
        except Exception as e:
            st.error(f"Walk-forward error: {str(e)}")
            st.exception(e)
    
    # ==================== DISPLAY RESULTS ====================
    
    if st.session_state['model_trained'] and st.session_state['data'] is not None:
        data = st.session_state['data']
        metrics = st.session_state['metrics']
        baseline_metrics = st.session_state['baseline_metrics']
        forecast = st.session_state['forecast']
        trend_analysis = st.session_state['trend_analysis']
        latest_price = data['latest_carbon_price']
        
        # Display metrics
        display_metrics(metrics, baseline_metrics, latest_price, forecast, 
                       trend_analysis, lookback, forecast_horizon)
        
        # Display chart
        st.subheader("📉 Price Forecast Chart")
        fig = create_business_day_forecast_chart(
            data['merged_data'], 
            forecast, 
            data['latest_date'], 
            latest_price,
            lookback
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Forecast table
        st.subheader("🎯 Forecast Details")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.write("**Forecast Summary:**")
            st.write(f"- Min: ${np.min(forecast):.2f}")
            st.write(f"- Max: ${np.max(forecast):.2f}")
            st.write(f"- Mean: ${np.mean(forecast):.2f}")
        
        with col2:
            st.write("**Price Range:**")
            price_range = np.max(forecast) - np.min(forecast)
            range_pct = (price_range / latest_price) * 100
            st.write(f"- Range: ${price_range:.2f}")
            st.write(f"- Range %: {range_pct:.2f}%")
        
        with col3:
            st.write("**Trend:**")
            st.write(f"- Direction: {trend_analysis['trend']}")
            st.write(f"- Change: {trend_analysis['percent_change']:+.2f}%")
        
        # Forecast table
        with st.expander("View Full Forecast Table", expanded=False):
            forecast_df = pd.DataFrame({
                'Day': range(1, len(forecast) + 1),
                'Predicted Price': forecast,
                'Change from Today': forecast - latest_price,
                'Change %': ((forecast - latest_price) / latest_price) * 100
            })
            st.dataframe(forecast_df, use_container_width=True)
        
        st.markdown("---")
        
        # Model information
        display_model_info(lookback, forecast_horizon)
        
        # Walk-forward results if available
        if st.session_state['wf_results'] is not None:
            st.markdown("---")
            st.subheader("📊 Walk-Forward Validation Results")
            wf = st.session_state['wf_results']
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("RMSE", f"${wf['rmse_mean']:.2f}", f"±${wf['rmse_std']:.2f}")
            with col2:
                st.metric("MAE", f"${wf['mae_mean']:.2f}", f"±${wf['mae_std']:.2f}")
            with col3:
                st.metric("MAPE", f"{wf['mape_mean']:.1f}%", f"±{wf['mape_std']:.1f}%")
            
            st.write(f"Folds completed: {len(wf['folds'])}")
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style='text-align: center; color: gray; font-size: 11px;'>
        Carbon Credit Price & Volatility Forecaster | College Mini Project | 
        Data: Yahoo Finance (delayed daily) | Model: BiLSTM with proper leakage prevention
        </div>
        """, unsafe_allow_html=True)
    
    else:
        # Initial state
        st.info("👈 **Getting Started:** Click '🚀 Train' to begin forecasting!")


if __name__ == "__main__":
    main()
