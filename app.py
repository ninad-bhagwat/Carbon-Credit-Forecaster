"""
Streamlit Dashboard for Carbon Credit Price & Volatility Forecaster
Main application interface for the BiLSTM forecasting model.

IMPROVEMENTS:
- Proper error handling for yfinance failures
- Dynamic UI text (uses slider values, not hardcoded)
- Ticker validation, removed fake tickers
- Trading-day forecast dates (weekends and NYSE holidays skipped)
- Model caching with settings hash
- Random seed control for reproducibility
- Enhanced baseline comparison with per-window naive
- Realized volatility calculations
- Corrected BiLSTM description (no "future context" claim)
- Delayed data disclaimer (not "real-time")

UI:
- Dark "carbon" theme (.streamlit/config.toml + injected CSS)
- KPI cards, tabbed results, styled Plotly charts
- Step-by-step training status, onboarding empty state
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
import logging
from datetime import timedelta
from pathlib import Path
import hashlib
from html import escape
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, Holiday, nearest_workday, USMartinLutherKingJr, USPresidentsDay,
    GoodFriday, USMemorialDay, USLaborDay, USThanksgivingDay,
)
from pandas.tseries.offsets import CustomBusinessDay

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

# ==================== DESIGN TOKENS ====================

COLORS = {
    "bg": "#0a100e",
    "surface": "#111a17",
    "surface_2": "#16221e",
    "border": "#1f2e29",
    "text": "#e6efe9",
    "muted": "#8aa39a",
    "faint": "#5d746b",
    "accent": "#34d399",      # emerald – forecast / positive
    "accent_soft": "rgba(52, 211, 153, 0.14)",
    "history": "#7dd3fc",     # sky – historical series
    "warn": "#fbbf24",
    "danger": "#f87171",
}

TICKER_INFO = {
    "KRBN": "KraneShares Global Carbon Strategy ETF",
    "GRN": "iPath Series B Carbon ETN",
    "KCCA": "KraneShares California Carbon Allowance ETF",
}

# ==================== PAGE CONFIG ====================

st.set_page_config(
    page_title="Carbon Credit Forecaster",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

html, body, [class*="css"], .stApp, button, input, textarea, select {{
    font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}}
.stApp {{
    background:
        radial-gradient(1200px 500px at 85% -10%, rgba(52,211,153,0.08), transparent 60%),
        radial-gradient(900px 400px at -10% 0%, rgba(125,211,252,0.05), transparent 60%),
        {COLORS['bg']};
}}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1320px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
h1, h2, h3, h4 {{ letter-spacing: -0.02em; }}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {{ border-right: 1px solid {COLORS['border']}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}
.sb-brand {{ display:flex; align-items:center; gap:.7rem; padding:.2rem 0 1rem; }}
.sb-logo {{
    width:38px; height:38px; border-radius:10px; display:grid; place-items:center; font-size:1.2rem;
    background: linear-gradient(135deg, {COLORS['accent']}, #059669);
    box-shadow: 0 6px 20px rgba(52,211,153,0.25);
}}
.sb-title {{ font-weight:700; font-size:1rem; line-height:1.15; color:{COLORS['text']}; }}
.sb-sub {{ font-size:.72rem; color:{COLORS['muted']}; letter-spacing:.04em; text-transform:uppercase; }}
.sb-section {{
    font-size:.68rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase;
    color:{COLORS['faint']}; margin:1.1rem 0 .35rem;
}}
.sb-foot {{
    margin-top:.8rem; padding:.7rem .8rem; border-radius:10px; font-size:.75rem;
    background:{COLORS['surface']}; border:1px solid {COLORS['border']}; color:{COLORS['muted']};
    display:flex; justify-content:space-between;
}}
.sb-foot code {{ font-family:'JetBrains Mono', monospace; color:{COLORS['accent']}; background:none; padding:0; }}

/* ---------- Hero ---------- */
.hero {{
    position:relative; overflow:hidden; border-radius:18px; padding:1.8rem 2rem 1.6rem;
    background: linear-gradient(135deg, rgba(17,26,23,0.95), rgba(13,21,18,0.95));
    border:1px solid {COLORS['border']}; margin-bottom:1.4rem;
}}
.hero::after {{
    content:""; position:absolute; right:-80px; top:-80px; width:320px; height:320px; border-radius:50%;
    background: radial-gradient(circle, rgba(52,211,153,0.18), transparent 65%);
}}
.hero-eyebrow {{
    display:inline-flex; align-items:center; gap:.45rem; font-size:.72rem; font-weight:600;
    letter-spacing:.1em; text-transform:uppercase; color:{COLORS['accent']};
}}
.live-dot {{ width:7px; height:7px; border-radius:50%; background:{COLORS['accent']};
    box-shadow:0 0 0 4px rgba(52,211,153,0.18); }}
.hero h1 {{ font-size:2.1rem; font-weight:800; margin:.45rem 0 .35rem; padding:0; color:{COLORS['text']}; }}
.hero h1 span {{
    background: linear-gradient(90deg, {COLORS['accent']}, {COLORS['history']});
    -webkit-background-clip:text; background-clip:text; color:transparent;
}}
.hero.compact {{ padding:1.3rem 1.6rem 1.2rem; }}
.hero.compact h1 {{ font-size:1.6rem; }}
.hero p {{ color:{COLORS['muted']}; max-width:720px; margin:0 0 1rem; font-size:.95rem; line-height:1.55; }}
.chips {{ display:flex; flex-wrap:wrap; gap:.45rem; position:relative; z-index:1; }}
.chip {{
    font-size:.76rem; padding:.28rem .7rem; border-radius:999px; color:{COLORS['text']};
    background:{COLORS['surface_2']}; border:1px solid {COLORS['border']};
}}
.chip b {{ color:{COLORS['accent']}; font-weight:600; }}
.chip.warn {{ color:{COLORS['warn']}; border-color:rgba(251,191,36,0.3); background:rgba(251,191,36,0.06); }}

/* ---------- KPI cards ---------- */
.kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:1rem; margin:.2rem 0 1.4rem; }}
.kpi {{
    position:relative; padding:1.1rem 1.2rem; border-radius:14px;
    background:{COLORS['surface']}; border:1px solid {COLORS['border']};
    transition: border-color .2s ease, transform .2s ease;
}}
.kpi:hover {{ border-color:rgba(52,211,153,0.35); transform:translateY(-1px); }}
.kpi-label {{ padding-right:1.8rem; font-size:.74rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase; color:{COLORS['muted']}; }}
.kpi-value {{ font-size:1.75rem; font-weight:700; margin:.35rem 0 .25rem; color:{COLORS['text']};
    font-variant-numeric: tabular-nums; letter-spacing:-0.02em; }}
.kpi-sub {{ font-size:.8rem; color:{COLORS['muted']}; }}
.kpi-icon {{ position:absolute; right:1rem; top:1rem; font-size:1.05rem; opacity:.75; }}
.pos {{ color:{COLORS['accent']} !important; }}
.neg {{ color:{COLORS['danger']} !important; }}
.neu {{ color:{COLORS['warn']} !important; }}
.badge {{
    display:inline-block; white-space:nowrap; font-size:.72rem; font-weight:600; padding:.12rem .5rem; border-radius:6px; margin-right:.3rem;
}}
.badge.pos {{ background:rgba(52,211,153,0.12); }}
.badge.neg {{ background:rgba(248,113,113,0.12); }}
.badge.neu {{ background:rgba(251,191,36,0.12); }}

/* ---------- Section headings ---------- */
.section-title {{ font-size:1.05rem; font-weight:700; margin:.4rem 0 .15rem; color:{COLORS['text']}; }}
.section-sub {{ font-size:.85rem; color:{COLORS['muted']}; margin-bottom:.7rem; }}

/* ---------- Comparison table ---------- */
.cmp {{ width:100%; border-collapse:separate; border-spacing:0; font-size:.88rem;
    border:1px solid {COLORS['border']}; border-radius:12px; overflow:hidden; }}
.cmp th {{ text-align:left; font-size:.7rem; letter-spacing:.08em; text-transform:uppercase; color:{COLORS['muted']};
    background:{COLORS['surface_2']}; padding:.7rem .9rem; font-weight:600; }}
.cmp td {{ padding:.7rem .9rem; border-top:1px solid {COLORS['border']}; color:{COLORS['text']};
    font-variant-numeric: tabular-nums; background:{COLORS['surface']}; }}
.cmp tr.hl td {{ background:rgba(52,211,153,0.06); }}
.cmp td.num {{ font-family:'JetBrains Mono', monospace; font-size:.83rem; }}
.cmp .best {{ color:{COLORS['accent']}; font-weight:700; }}
.cmp .desc {{ color:{COLORS['muted']}; font-size:.78rem; }}

/* ---------- Verdict banner ---------- */
.verdict {{ display:flex; gap:.9rem; align-items:flex-start; padding:1rem 1.2rem; border-radius:12px; margin-top:1rem; }}
.verdict.good {{ background:rgba(52,211,153,0.08); border:1px solid rgba(52,211,153,0.3); }}
.verdict.bad  {{ background:rgba(248,113,113,0.08); border:1px solid rgba(248,113,113,0.3); }}
.verdict .v-icon {{ font-size:1.3rem; line-height:1; }}
.verdict .v-title {{ font-weight:700; }}
.verdict .v-body {{ color:{COLORS['muted']}; font-size:.86rem; margin-top:.15rem; }}

/* ---------- Empty state ---------- */
.steps {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:1rem; margin-top:.4rem; }}
@media (max-width: 900px) {{ .steps {{ grid-template-columns:1fr; }} }}
.step {{ padding:1.3rem; border-radius:14px; background:{COLORS['surface']}; border:1px solid {COLORS['border']}; }}
.step-n {{ width:30px; height:30px; border-radius:8px; display:grid; place-items:center; font-weight:700; font-size:.85rem;
    background:{COLORS['accent_soft']}; color:{COLORS['accent']}; margin-bottom:.8rem; }}
.step-t {{ font-weight:700; margin-bottom:.3rem; }}
.step-d {{ color:{COLORS['muted']}; font-size:.86rem; line-height:1.5; }}
.cta {{ margin-top:1.2rem; padding:1rem 1.2rem; border-radius:12px; border:1px dashed rgba(52,211,153,0.4);
    color:{COLORS['muted']}; font-size:.9rem; background:rgba(52,211,153,0.04); }}
.cta b {{ color:{COLORS['accent']}; }}

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] {{ gap:.25rem; border-bottom:1px solid {COLORS['border']}; }}
.stTabs [data-baseweb="tab"] {{ padding:.55rem .95rem; font-weight:600; }}
.stTabs [aria-selected="true"] {{ color:{COLORS['accent']}; }}

/* ---------- Widgets ---------- */
div[data-testid="stExpander"] details {{ background:{COLORS['surface']}; border-color:{COLORS['border']}; }}
div[data-testid="stMetric"] {{ background:{COLORS['surface']}; border:1px solid {COLORS['border']};
    padding:.9rem 1rem; border-radius:12px; }}
.stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, {COLORS['accent']}, #10b981); color:#04221a; border:none; font-weight:700;
    box-shadow: 0 8px 22px rgba(52,211,153,0.22);
}}
.stButton > button[kind="primary"]:hover {{ filter:brightness(1.07); color:#04221a; }}

/* ---------- Footer ---------- */
.footer {{ text-align:center; color:{COLORS['faint']}; font-size:.75rem; margin-top:2.5rem; padding-top:1.2rem;
    border-top:1px solid {COLORS['border']}; }}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==================== SESSION STATE ====================

for _key, _default in {
    'data': None,
    'model_result': None,
    'metrics': None,
    'baseline_metrics': None,
    'forecast': None,
    'trend_analysis': None,
    'model_trained': False,
    'wf_results': None,
}.items():
    if _key not in st.session_state:
        st.session_state[_key] = _default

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


@st.cache_data(ttl=3600, show_spinner=False)  # Cache for 1 hour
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


# ==================== UI HELPERS ====================

def tone_class(value, inverse=False):
    """Map a signed number to a CSS tone class."""
    if value == 0:
        return "neu"
    positive = value > 0
    if inverse:
        positive = not positive
    return "pos" if positive else "neg"


def section(title, subtitle=None):
    html = f"<div class='section-title'>{escape(title)}</div>"
    if subtitle:
        html += f"<div class='section-sub'>{subtitle}</div>"
    st.markdown(html, unsafe_allow_html=True)


def kpi_card(label, value, sub="", icon="", value_class=""):
    return (
        f"<div class='kpi'><div class='kpi-icon'>{icon}</div>"
        f"<div class='kpi-label'>{escape(label)}</div>"
        f"<div class='kpi-value {value_class}'>{value}</div>"
        f"<div class='kpi-sub'>{sub}</div></div>"
    )


def render_kpis(cards):
    st.markdown(f"<div class='kpi-grid'>{''.join(cards)}</div>", unsafe_allow_html=True)


def style_fig(fig, height=440, title=None):
    """Apply the dashboard's dark chart styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=COLORS['text']), x=0, xanchor='left',
                   y=0.97, yanchor='top', yref='container') if title else None,
        height=height,
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Inter, system-ui, sans-serif", color=COLORS['muted'], size=12),
        margin=dict(l=10, r=10, t=72 if title else 34, b=10),
        hovermode='x unified',
        hoverlabel=dict(bgcolor=COLORS['surface_2'], bordercolor=COLORS['border'],
                        font=dict(color=COLORS['text'], family="Inter")),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0,
                    bgcolor='rgba(0,0,0,0)', font=dict(color=COLORS['muted'])),
    )
    fig.update_xaxes(showgrid=False, linecolor=COLORS['border'], zeroline=False,
                     tickfont=dict(color=COLORS['faint']))
    fig.update_yaxes(gridcolor='rgba(138,163,154,0.10)', zeroline=False,
                     tickfont=dict(color=COLORS['faint']))
    return fig


PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}


# ==================== TRADING CALENDAR ====================

class NYSEHolidayCalendar(AbstractHolidayCalendar):
    """Regular NYSE full-day closures (the ETFs trade on NYSE Arca)."""
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=nearest_workday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
    ]


TRADING_DAY = CustomBusinessDay(calendar=NYSEHolidayCalendar())


def future_trading_days(last_date, periods):
    """The next `periods` trading days after last_date (skips weekends and NYSE holidays)."""
    return pd.date_range(start=pd.Timestamp(last_date) + TRADING_DAY, periods=periods, freq=TRADING_DAY)


# ==================== CHARTS ====================

def create_business_day_forecast_chart(merged_data, forecast_prices, latest_date, latest_price, lookback):
    """
    Create Plotly chart using business days for all horizon points.

    Forecast dates are trading days (weekends and NYSE holidays skipped).
    """
    # Historical data (last 120 days for context)
    hist_data = merged_data[['carbon_close']].tail(120)

    # Generate future business dates
    last_date = merged_data.index[-1]
    future_dates = future_trading_days(last_date, len(forecast_prices))

    fig = go.Figure()

    # Historical data with soft area fill
    fig.add_trace(go.Scatter(
        x=hist_data.index,
        y=hist_data['carbon_close'].values,
        mode='lines',
        name='Historical',
        line=dict(color=COLORS['history'], width=2.2),
        fill='tozeroy',
        fillcolor='rgba(125,211,252,0.06)',
        hovertemplate='$%{y:.2f}<extra>Historical</extra>'
    ))

    # Forecast: bridge from the last observed price so the lines connect
    fc_x = [last_date] + list(future_dates)
    fc_y = [float(hist_data['carbon_close'].values[-1])] + list(np.asarray(forecast_prices, dtype=float))
    fig.add_trace(go.Scatter(
        x=fc_x,
        y=fc_y,
        mode='lines+markers',
        name=f'Forecast ({len(forecast_prices)}d)',
        line=dict(color=COLORS['accent'], width=2.4, dash='dot'),
        marker=dict(size=5, color=COLORS['accent'], line=dict(width=0)),
        fill='tozeroy',
        fillcolor='rgba(52,211,153,0.07)',
        hovertemplate='$%{y:.2f}<extra>Forecast</extra>'
    ))

    # Shade forecast region + "today" marker
    fig.add_vrect(x0=last_date, x1=future_dates[-1], fillcolor=COLORS['accent'], opacity=0.04, line_width=0)
    fig.add_vline(x=last_date, line_dash="dash", line_color=COLORS['faint'], line_width=1)
    fig.add_annotation(x=last_date, y=0.98, yref='paper', text="Last close", showarrow=False,
                       xanchor='left', yanchor='top', xshift=6,
                       font=dict(size=11, color=COLORS['muted']))

    y_all = np.concatenate([hist_data['carbon_close'].values, np.asarray(forecast_prices, dtype=float)])
    pad = (y_all.max() - y_all.min()) * 0.12 or 1.0
    fig.update_yaxes(range=[y_all.min() - pad, y_all.max() + pad], tickprefix='$')

    return style_fig(fig, height=470)


def create_baseline_bar_chart(metrics, baseline_metrics):
    names = ['BiLSTM', 'Naive', 'Drift', '20-day MA']
    vals = [metrics['rmse'], baseline_metrics['naive']['rmse'],
            baseline_metrics['drift']['rmse'], baseline_metrics['ma']['rmse']]
    best = int(np.argmin(vals))
    colors = [COLORS['accent'] if i == best else ('#2b4a3f' if i == 0 else '#26332f') for i in range(len(vals))]
    if best != 0:
        colors[0] = COLORS['history']
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation='h', marker=dict(color=colors, line=dict(width=0)),
        text=[f"${v:.2f}" for v in vals], textposition='outside', cliponaxis=False,
        textfont=dict(color=COLORS['text'], family="JetBrains Mono, monospace", size=12),
        hovertemplate='%{y}: $%{x:.4f}<extra></extra>'
    ))
    fig.update_yaxes(autorange='reversed', showgrid=False)
    fig.update_xaxes(showgrid=True, gridcolor='rgba(138,163,154,0.10)', tickprefix='$',
                     range=[0, max(vals) * 1.3])
    fig = style_fig(fig, height=280, title='Test RMSE — lower is better')
    fig.update_layout(hovermode='closest', showlegend=False)
    return fig


def create_horizon_chart(metrics):
    h_rmse = np.asarray(metrics.get('horizon_rmse', []), dtype=float).ravel()
    h_mae = np.asarray(metrics.get('horizon_mae', []), dtype=float).ravel()
    days = np.arange(1, len(h_rmse) + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=days, y=h_rmse, name='RMSE', mode='lines',
                             line=dict(color=COLORS['accent'], width=2.2),
                             fill='tozeroy', fillcolor='rgba(52,211,153,0.08)',
                             hovertemplate='$%{y:.3f}'))
    if len(h_mae) == len(h_rmse):
        fig.add_trace(go.Scatter(x=days, y=h_mae, name='MAE', mode='lines',
                                 line=dict(color=COLORS['history'], width=2, dash='dot'),
                                 hovertemplate='$%{y:.3f}'))
    fig.update_xaxes(title=dict(text='Days ahead', font=dict(color=COLORS['faint'])))
    fig.update_yaxes(tickprefix='$')
    return style_fig(fig, height=280, title='Error by forecast day')


def create_loss_chart(history):
    train = history.get('train_losses', [])
    val = history.get('val_losses', [])
    epochs = np.arange(1, max(len(train), len(val)) + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs[:len(train)], y=train, name='Train loss', mode='lines+markers',
                             line=dict(color=COLORS['history'], width=2.2), marker=dict(size=5)))
    fig.add_trace(go.Scatter(x=epochs[:len(val)], y=val, name='Validation loss', mode='lines+markers',
                             line=dict(color=COLORS['accent'], width=2.2), marker=dict(size=5)))
    if len(val):
        best_ep = int(np.argmin(val)) + 1
        fig.add_vline(x=best_ep, line_dash='dash', line_color=COLORS['faint'], line_width=1)
        fig.add_annotation(x=best_ep, y=0.98, yref='paper', text=f"Best epoch {best_ep}", showarrow=False,
                           xanchor='left', yanchor='top', xshift=6, font=dict(size=11, color=COLORS['muted']))
    fig.update_xaxes(title=dict(text='Epoch', font=dict(color=COLORS['faint'])), dtick=1)
    fig.update_yaxes(title=dict(text='MSE (scaled)', font=dict(color=COLORS['faint'])))
    return style_fig(fig, height=380)


def create_wf_chart(wf):
    folds = wf['folds']
    fig = go.Figure(go.Bar(
        x=[f"Fold {f['fold']}" for f in folds], y=[f['rmse'] for f in folds],
        marker=dict(color=COLORS['accent'], opacity=0.85, line=dict(width=0)),
        text=[f"${f['rmse']:.2f}" for f in folds], textposition='outside',
        textfont=dict(color=COLORS['text'], family="JetBrains Mono, monospace"),
        hovertemplate='%{x}: $%{y:.4f}<extra></extra>', name='RMSE'
    ))
    fig.add_hline(y=wf['rmse_mean'], line_dash='dash', line_color=COLORS['warn'], line_width=1,
                  annotation_text=f"mean ${wf['rmse_mean']:.2f}", annotation_position='top left',
                  annotation_font=dict(color=COLORS['warn'], size=11))
    fig.update_yaxes(tickprefix='$')
    fig = style_fig(fig, height=320, title='RMSE per fold')
    fig.update_layout(hovermode='closest', showlegend=False)
    return fig


# ==================== SECTIONS ====================

def html_block(markup):
    """Render raw HTML; strips indentation/blank lines so Markdown never turns it into a code block."""
    st.markdown("\n".join(ln.strip() for ln in markup.splitlines() if ln.strip()), unsafe_allow_html=True)


def render_hero(ticker, lookback, horizon, years, trained):
    status = "Model ready" if trained else "Awaiting training"
    html_block(f"""
    <div class="hero{' compact' if trained else ''}">
        <div class="hero-eyebrow"><span class="live-dot"></span> {status}</div>
        <h1>Carbon Credit <span>Price &amp; Volatility</span> Forecaster</h1>
        {'' if trained else '''<p>A bidirectional LSTM trained on carbon ETF prices with Brent crude and natural gas as
        exogenous signals — evaluated honestly against naive, drift and moving-average baselines
        with leakage-safe chronological splits.</p>'''}
        <div class="chips">
            <span class="chip">Ticker <b>{escape(ticker)}</b></span>
            <span class="chip">Lookback <b>{lookback}d</b></span>
            <span class="chip">Horizon <b>{horizon}d</b></span>
            <span class="chip">History <b>{years}y</b></span>
            <span class="chip warn">Delayed end-of-day data · Educational use only</span>
        </div>
    </div>
    """)


def render_empty_state():
    st.markdown("""
    <div class="steps">
        <div class="step"><div class="step-n">1</div><div class="step-t">Configure</div>
            <div class="step-d">Pick a carbon ETF and set the lookback window, forecast horizon and
            history length in the sidebar. Advanced settings control the network size.</div></div>
        <div class="step"><div class="step-n">2</div><div class="step-t">Train &amp; evaluate</div>
            <div class="step-d">Data is downloaded from Yahoo Finance, split chronologically, scaled on the
            training set only, and the BiLSTM is trained with early stopping.</div></div>
        <div class="step"><div class="step-n">3</div><div class="step-t">Read the forecast</div>
            <div class="step-d">Compare the model against naive baselines, inspect per-day error and
            training curves, then stress-test with walk-forward validation.</div></div>
    </div>
    <div class="cta">Press <b>Train model</b> in the sidebar to get started — a full run usually takes under a minute on CPU.</div>
    """, unsafe_allow_html=True)


def display_metrics(metrics, baseline_metrics, latest_price, forecast_prices, trend_analysis,
                    lookback, horizon, latest_date=None):
    """Top-line KPI cards (dynamic text)."""
    avg_forecast = float(np.mean(forecast_prices))
    price_change = avg_forecast - latest_price
    pct_avg = price_change / latest_price * 100 if latest_price else 0
    vol_forecast = trend_analysis.get('volatility_forecast', 0)
    trend = trend_analysis['trend']
    pct = trend_analysis['percent_change']
    trend_cls = "pos" if "Bullish" in trend else ("neg" if "Bearish" in trend else "neu")
    trend_icon = "↗" if trend_cls == "pos" else ("↘" if trend_cls == "neg" else "→")
    date_txt = pd.Timestamp(latest_date).strftime('%d %b %Y') if latest_date is not None else "latest close"

    render_kpis([
        kpi_card("Latest price", f"${latest_price:.2f}", f"Close · {date_txt}", "💵"),
        kpi_card(f"{horizon}-day avg forecast", f"${avg_forecast:.2f}",
                 f"<span class='badge {tone_class(price_change)}'>{price_change:+.2f} ({pct_avg:+.2f}%)</span>vs today",
                 "🔮"),
        kpi_card("Forecast volatility", f"{vol_forecast:.1f}%",
                 "Annualised, from predicted daily returns", "🌊"),
        kpi_card("Market trend", f"{trend_icon} {escape(trend)}",
                 f"<span class='badge {trend_cls}'>{pct:+.2f}%</span>day {horizon} vs today", "🧭",
                 value_class=trend_cls),
    ])


def render_forecast_tab(data, forecast, latest_price, trend_analysis, lookback, horizon):
    section("Price forecast",
            f"Last 120 trading days of history followed by the {horizon}-trading-day forecast.")
    fig = create_business_day_forecast_chart(
        data['merged_data'], forecast, data['latest_date'], latest_price, lookback
    )
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)

    price_range = float(np.max(forecast) - np.min(forecast))
    range_pct = price_range / latest_price * 100

    lo_pct = (np.min(forecast) - latest_price) / latest_price * 100
    hi_pct = (np.max(forecast) - latest_price) / latest_price * 100
    end_pct = (forecast[-1] - latest_price) / latest_price * 100
    render_kpis([
        kpi_card("Forecast low", f"${np.min(forecast):.2f}",
                 f"<span class='badge {tone_class(lo_pct)}'>{lo_pct:+.2f}%</span>vs today", "⬇️"),
        kpi_card("Forecast high", f"${np.max(forecast):.2f}",
                 f"<span class='badge {tone_class(hi_pct)}'>{hi_pct:+.2f}%</span>vs today", "⬆️"),
        kpi_card(f"Day {horizon} price", f"${forecast[-1]:.2f}",
                 f"<span class='badge {tone_class(end_pct)}'>{end_pct:+.2f}%</span>vs today", "🏁"),
        kpi_card("Range", f"${price_range:.2f}", f"{range_pct:.2f}% of current price", "↔️"),
    ])

    st.write("")
    with st.expander("Full forecast table", expanded=False, icon=":material/table_rows:"):
        last_date = data['merged_data'].index[-1]
        dates = future_trading_days(last_date, len(forecast))
        forecast_df = pd.DataFrame({
            'Day': range(1, len(forecast) + 1),
            'Date': dates,
            'Predicted Price': forecast,
            'Change ($)': forecast - latest_price,
            'Change %': ((forecast - latest_price) / latest_price) * 100
        })
        st.dataframe(
            forecast_df, hide_index=True, width="stretch",
            column_config={
                'Day': st.column_config.NumberColumn(width='small'),
                'Date': st.column_config.DateColumn(format='ddd, D MMM YYYY'),
                'Predicted Price': st.column_config.NumberColumn(format='$%.2f'),
                'Change ($)': st.column_config.NumberColumn('Change from today ($)', format='%+.2f'),
                'Change %': st.column_config.ProgressColumn(
                    format='%+.2f%%',
                    min_value=float(min(forecast_df['Change %'].min(), 0)),
                    max_value=float(max(forecast_df['Change %'].max(), 0.01)),
                ),
            },
        )
        st.download_button(
            "Download CSV", forecast_df.to_csv(index=False).encode(),
            file_name=f"forecast_{horizon}d.csv", mime="text/csv", icon=":material/download:"
        )


def render_performance_tab(metrics, baseline_metrics):
    section("Model vs. baselines",
            "Held-out test set. A forecaster is only useful if it beats simply repeating the last price.")

    naive = baseline_metrics['naive']
    rows = [
        ("BiLSTM", "Bidirectional LSTM (this model)", metrics, True),
        ("Naive", "Last price repeated", naive, False),
        ("Drift", "Linear extrapolation", baseline_metrics['drift'], False),
        ("20-day MA", "Moving average repeated", baseline_metrics['ma'], False),
    ]
    best = {k: min(r[2][k] for r in rows) for k in ('rmse', 'mae', 'mape')}

    def cell(v, k, fmt):
        cls = "num best" if np.isclose(v, best[k]) else "num"
        return f"<td class='{cls}'>{fmt.format(v)}</td>"

    body = ""
    for name, desc, m, hl in rows:
        vs = (naive['rmse'] - m['rmse']) / naive['rmse'] * 100 if naive['rmse'] else 0
        vs_html = "—" if name == "Naive" else f"<span class='badge {tone_class(vs)}'>{vs:+.1f}%</span>"
        body += (
            f"<tr class='{'hl' if hl else ''}'><td><b>{name}</b><br><span class='desc'>{desc}</span></td>"
            + cell(m['rmse'], 'rmse', "${:.4f}") + cell(m['mae'], 'mae', "${:.4f}")
            + cell(m['mape'], 'mape', "{:.2f}%") + f"<td>{vs_html}</td></tr>"
        )

    st.markdown(
        "<table class='cmp'><thead><tr><th>Model</th><th>RMSE</th><th>MAE</th><th>MAPE</th>"
        f"<th>RMSE vs naive</th></tr></thead><tbody>{body}</tbody></table>",
        unsafe_allow_html=True,
    )
    rmse_imp = (naive['rmse'] - metrics['rmse']) / naive['rmse'] * 100
    mae_imp = (naive['mae'] - metrics['mae']) / naive['mae'] * 100
    if rmse_imp > 0:
        st.markdown(
            f"<div class='verdict good'><div class='v-icon'>✅</div><div>"
            f"<div class='v-title'>Beats the naive baseline by {rmse_imp:.1f}% RMSE</div>"
            f"<div class='v-body'>MAE improvement: {mae_imp:+.1f}% · Directional accuracy "
            f"{metrics['directional_accuracy']:.1f}%</div></div></div>",
            unsafe_allow_html=True)
    else:
        st.markdown(
            f"<div class='verdict bad'><div class='v-icon'>⚠️</div><div>"
            f"<div class='v-title'>Does not beat the naive baseline ({rmse_imp:+.1f}% RMSE)</div>"
            f"<div class='v-body'>MAE vs naive: {mae_imp:+.1f}% · Directional accuracy "
            f"{metrics['directional_accuracy']:.1f}%. Try a different lookback, more epochs, or run "
            f"walk-forward validation to see if this period is unusually hard.</div></div></div>",
            unsafe_allow_html=True)

    st.write("")
    left, right = st.columns(2, gap="large")
    with left:
        st.plotly_chart(create_baseline_bar_chart(metrics, baseline_metrics), width="stretch",
                        config=PLOTLY_CONFIG)
    with right:
        if len(np.asarray(metrics.get('horizon_rmse', []))):
            st.plotly_chart(create_horizon_chart(metrics), width="stretch", config=PLOTLY_CONFIG)


def render_training_tab(model_result, data):
    history = model_result['history']
    hp = model_result['hyperparameters']
    section("Training run",
            "Loss on the scaled target. Early stopping halts training once validation loss stops improving "
            "and restores the weights from the best epoch.")

    n_run = len(history.get('train_losses', []))
    render_kpis([
        kpi_card("Epochs run", f"{n_run}<span style='font-size:1rem;color:{COLORS['muted']}'> / {hp['epochs']}</span>",
                 "stopped early" if n_run < hp['epochs'] else "ran to max epochs", "⏱️"),
        kpi_card("Best val loss", f"{history['best_val_loss']:.5f}",
                 f"epoch {history['best_epoch']} · weights restored" if history.get('best_epoch') else "MSE on scaled prices",
                 "🎯"),
        kpi_card("Device", escape(str(model_result['device']).upper()), "PyTorch backend", "🖥️"),
        kpi_card("Windows", f"{data['n_train']:,}", f"train · {data['n_val']:,} val · {data['n_test']:,} test", "🧩"),
    ])

    st.plotly_chart(create_loss_chart(history), width="stretch", config=PLOTLY_CONFIG)

    with st.expander("Hyperparameters", icon=":material/tune:"):
        hp_df = pd.DataFrame({
            'Parameter': ['Hidden size', 'LSTM layers', 'Dropout', 'Learning rate', 'Batch size', 'Max epochs',
                          'Input features', 'Lookback', 'Horizon'],
            'Value': [str(hp['hidden_size']), str(hp['num_layers']), str(hp['dropout']), str(hp['learning_rate']),
                      str(hp['batch_size']), str(hp['epochs']), str(data['n_features']),
                      f"{data['lookback']} days", f"{data['forecast_horizon']} days"],
        })
        st.dataframe(hp_df, hide_index=True, width="stretch")


def render_walkforward_tab():
    wf = st.session_state['wf_results']
    section("Walk-forward validation",
            "Retrains on expanding windows and tests on the next unseen block — a stricter reliability check.")
    if wf is None:
        st.markdown(
            "<div class='cta'>Not run yet. Press <b>Validate</b> in the sidebar to train 5 folds "
            "with the current settings (takes a few minutes).</div>",
            unsafe_allow_html=True)
        return
    if not wf['folds']:
        st.warning("Walk-forward finished but no folds completed — try a shorter lookback or horizon.")
        return

    render_kpis([
        kpi_card("Mean RMSE", f"${wf['rmse_mean']:.2f}", f"± ${wf['rmse_std']:.2f} across folds", "📏"),
        kpi_card("Mean MAE", f"${wf['mae_mean']:.2f}", f"± ${wf['mae_std']:.2f} across folds", "📐"),
        kpi_card("Mean MAPE", f"{wf['mape_mean']:.1f}%", f"± {wf['mape_std']:.1f}% across folds", "🎯"),
        kpi_card("Folds", f"{len(wf['folds'])}", "completed successfully", "🧪"),
    ])
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        st.plotly_chart(create_wf_chart(wf), width="stretch", config=PLOTLY_CONFIG)
    with right:
        st.dataframe(
            pd.DataFrame(wf['folds']), hide_index=True, width="stretch",
            column_config={
                'fold': st.column_config.NumberColumn('Fold'),
                'rmse': st.column_config.NumberColumn('RMSE', format='$%.3f'),
                'mae': st.column_config.NumberColumn('MAE', format='$%.3f'),
                'mape': st.column_config.NumberColumn('MAPE', format='%.2f%%'),
                'n_test': st.column_config.NumberColumn('Test windows'),
            },
        )


def display_model_info(lookback, horizon):
    """Display architecture and methodology (corrected text, dynamic parameters)."""

    section("Methodology", "How the data is prepared, how the model works, and where it can fail.")

    with st.expander("BiLSTM Architecture", expanded=False, icon=":material/neurology:"):
        st.markdown(f"""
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
        - **Early Stopping:** Patience=5 epochs, best-validation weights restored
        """)

    with st.expander("Data Processing", expanded=False, icon=":material/database:"):
        st.markdown(f"""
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

    with st.expander("Forecasting Logic", expanded=False, icon=":material/timeline:"):
        st.markdown(f"""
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
        - **Directional accuracy:** share of forecast days where the predicted move
          vs. the last observed price has the same sign as the actual move
        - If model RMSE > naive RMSE: model is worse than doing nothing
        - This is a hard test that many financial models fail
        """)

    with st.expander("Data Leakage Prevention", expanded=False, icon=":material/shield:"):
        st.markdown(f"""
        **Problem:** Training data statistics leaking into validation/test

        **Solution Implemented:**
        1. ✓ Split data chronologically FIRST (train → val → test)
        2. ✓ Fit MinMaxScaler only on training data
        3. ✓ Apply training scaler to val/test (no stat leakage)
        4. ✓ Leave {horizon}-day gap between splits (no lookahead)
        5. ✓ Sequences don't straddle split boundaries

        **Result:** Validation metrics represent true out-of-sample performance
        """)

    with st.expander("Limitations & Disclaimers", expanded=False, icon=":material/warning:"):
        st.markdown(f"""
        ⚠️ **This is an educational project. Do NOT use for real trading.**

        **Limitations:**
        1. **Point estimates only** – No confidence intervals
        2. **No black swan handling** – Cannot predict unprecedented events
        3. **Market regime changes** – Model learned from past, may not generalize
        4. **Limited data** – carbon ETFs only exist since 2020, and the app uses at most 5 years (~1,250 trading days)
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


# ==================== SIDEBAR ====================

def render_sidebar():
    sb = st.sidebar
    sb.markdown("""
    <div class="sb-brand">
        <div class="sb-logo">🌿</div>
        <div><div class="sb-title">Carbon Forecaster</div><div class="sb-sub">BiLSTM · Yahoo Finance</div></div>
    </div>
    """, unsafe_allow_html=True)

    sb.markdown("<div class='sb-section'>Market</div>", unsafe_allow_html=True)
    available_tickers = ['KRBN', 'GRN', 'KCCA']  # Valid carbon/green ETFs
    ticker = sb.selectbox(
        "Carbon ETF",
        options=available_tickers,
        index=0,
        help="Select carbon or green energy ETF"
    )
    sb.caption(TICKER_INFO.get(ticker, ""))
    years_data = sb.slider(
        "Years of history",
        min_value=2,
        max_value=5,  # carbon ETFs launched 2020; 5 years keeps all three tickers on the same window
        value=5,
        step=1,
        help="Years of daily prices to download (carbon ETFs exist since 2020)"
    )

    sb.markdown("<div class='sb-section'>Forecast window</div>", unsafe_allow_html=True)
    lookback = sb.slider(
        "Lookback (days)",
        min_value=30,
        max_value=120,
        value=60,
        step=10,
        help="Historical days for model input"
    )
    forecast_horizon = sb.slider(
        "Horizon (days)",
        min_value=10,
        max_value=60,
        value=30,
        step=10,
        help="Days to predict ahead"
    )

    sb.markdown("<div class='sb-section'>Model</div>", unsafe_allow_html=True)
    with sb.expander("Advanced parameters", icon=":material/tune:"):
        c1, c2 = st.columns(2)
        hidden_size = c1.number_input("Hidden size", min_value=16, max_value=128, value=32, step=16)
        num_layers = c2.number_input("LSTM layers", min_value=1, max_value=3, value=1)
        epochs = c1.number_input("Epochs", min_value=5, max_value=50, value=15)
        batch_size = c2.number_input("Batch size", min_value=8, max_value=64, value=32, step=8)
        dropout = st.slider("Dropout", min_value=0.0, max_value=0.5, value=0.2, step=0.05)
        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=2**31-1,
            value=42,
            help="Set seed for NumPy and PyTorch (reproducibility)"
        )

    sb.write("")
    train_button = sb.button("Train model", type="primary", icon=":material/rocket_launch:", width="stretch")
    c1, c2 = sb.columns(2)
    wf_button = c1.button("Validate", icon=":material/query_stats:", width="stretch",
                          help="Run 5-fold walk-forward validation on the loaded data (train a model first)")
    refresh_button = c2.button("Refresh", icon=":material/refresh:", width="stretch",
                               help="Clear cached data and results")

    sb.markdown(
        f"<div class='sb-foot'><span>Seed <code>{seed}</code></span>"
        f"<span>Config <code>{get_config_hash(ticker, years_data, lookback, forecast_horizon, seed)}</code></span></div>",
        unsafe_allow_html=True,
    )

    return dict(
        ticker=ticker, years_data=years_data, lookback=lookback, forecast_horizon=forecast_horizon,
        hidden_size=int(hidden_size), num_layers=int(num_layers), dropout=float(dropout),
        epochs=int(epochs), batch_size=int(batch_size), seed=int(seed),
        train_button=train_button, refresh_button=refresh_button, wf_button=wf_button,
    )


# ==================== ACTIONS ====================

def run_training(cfg):
    """Download data, train, evaluate and forecast; stores results in session state."""
    st.session_state['model_trained'] = False
    st.session_state['wf_results'] = None

    with st.status("Running forecasting pipeline…", expanded=True) as status:
        st.write(f"📥 Downloading {cfg['years_data']} years of {cfg['ticker']}, Brent & natural gas…")
        data, error = download_and_prepare_data(
            ticker=cfg['ticker'],
            years=cfg['years_data'],
            lookback=cfg['lookback'],
            horizon=cfg['forecast_horizon']
        )
        if error:
            status.update(label="Could not load market data", state="error")
            st.error(f"Error loading data: {error}")
            st.info("Possible causes:\n"
                    "- Ticker not found or insufficient data\n"
                    "- Yahoo Finance temporarily unavailable\n"
                    "- Date range too short for lookback+horizon")
            return False
        st.session_state['data'] = data

        st.write(f"🧠 Training BiLSTM ({cfg['epochs']} epochs max, {data['n_train']} training windows)…")
        try:
            model_result = create_and_train_model(
                data,
                epochs=cfg['epochs'],
                batch_size=cfg['batch_size'],
                hidden_size=cfg['hidden_size'],
                num_layers=cfg['num_layers'],
                dropout=cfg['dropout']
            )
            st.session_state['model_result'] = model_result
        except Exception as e:
            status.update(label="Training failed", state="error")
            st.error(f"Training error: {str(e)}")
            st.exception(e)
            return False

        st.write("📊 Evaluating on held-out test set and baselines…")
        try:
            metrics = evaluate_model(
                model_result['trainer'],
                data,
                device=model_result['device']
            )
            st.session_state['metrics'] = metrics

            baseline_metrics = evaluate_all_baselines(
                metrics['y_test_original'],
                data,
                data['scaler']
            )
            st.session_state['baseline_metrics'] = baseline_metrics
        except Exception as e:
            status.update(label="Evaluation failed", state="error")
            st.error(f"Evaluation error: {str(e)}")
            st.exception(e)
            return False

        st.write(f"🔮 Generating {cfg['forecast_horizon']}-day forecast…")
        try:
            forecast = generate_forecast(
                model_result['trainer'],
                data['latest_scaled_data'],
                data['scaler'],
                forecast_horizon=cfg['forecast_horizon'],
                device=model_result['device']
            )
            st.session_state['forecast'] = forecast

            trend_analysis = analyze_trend(data['latest_carbon_price'], forecast)
            st.session_state['trend_analysis'] = trend_analysis
        except Exception as e:
            status.update(label="Forecast failed", state="error")
            st.error(f"Forecast error: {str(e)}")
            st.exception(e)
            return False

        status.update(label="Pipeline complete", state="complete", expanded=False)

    st.session_state['model_trained'] = True
    st.toast("Training complete", icon="✅")
    return True


def run_walk_forward(cfg):
    with st.status("Running walk-forward validation (5 folds)…", expanded=False) as status:
        try:
            wf_results = walk_forward_validation(
                st.session_state['data'],
                n_folds=5,
                # Must match the loaded data's windows, not the (possibly changed) sliders
                lookback=st.session_state['data']['lookback'],
                forecast_horizon=st.session_state['data']['forecast_horizon'],
                hidden_size=cfg['hidden_size'],
                num_layers=cfg['num_layers'],
                dropout=cfg['dropout'],
                batch_size=cfg['batch_size'],
                epochs=cfg['epochs']
            )
            if wf_results is None:
                status.update(label="Walk-forward validation failed", state="error")
                st.error("No folds completed — check the terminal log for details.")
                return
            st.session_state['wf_results'] = wf_results
            status.update(label="Walk-forward validation complete", state="complete")
            st.toast("Walk-forward validation complete — see the Walk-forward tab", icon="✅")
        except Exception as e:
            status.update(label="Walk-forward failed", state="error")
            st.error(f"Walk-forward error: {str(e)}")
            st.exception(e)


# ==================== MAIN ====================

def main():
    """Main Streamlit application."""

    cfg = render_sidebar()

    # Set seeds
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg['seed'])

    # Validate ticker
    is_valid, error_msg = validate_ticker(cfg['ticker'])
    if not is_valid:
        st.sidebar.error(error_msg)
        return

    hero_slot = st.empty()
    with hero_slot.container():
        render_hero(cfg['ticker'], cfg['lookback'], cfg['forecast_horizon'], cfg['years_data'],
                    st.session_state['model_trained'])

    # ==================== ACTIONS ====================

    if cfg['train_button']:
        run_training(cfg)
    elif cfg['refresh_button']:
        st.cache_data.clear()
        for k in ('data', 'model_result', 'metrics', 'baseline_metrics', 'forecast', 'trend_analysis', 'wf_results'):
            st.session_state[k] = None
        st.session_state['model_trained'] = False
        st.rerun()
    elif cfg['wf_button']:
        if st.session_state['data'] is None:
            st.warning("Train a model first — walk-forward validation reuses the downloaded data.",
                       icon=":material/info:")
        else:
            run_walk_forward(cfg)

    trained = st.session_state['model_trained'] and st.session_state['data'] is not None

    hero_slot.empty()
    with hero_slot.container():
        render_hero(cfg['ticker'], cfg['lookback'], cfg['forecast_horizon'], cfg['years_data'], trained)

    # ==================== DISPLAY RESULTS ====================

    if trained:
        data = st.session_state['data']
        metrics = st.session_state['metrics']
        baseline_metrics = st.session_state['baseline_metrics']
        forecast = st.session_state['forecast']
        trend_analysis = st.session_state['trend_analysis']
        latest_price = data['latest_carbon_price']
        # Use the settings the model was actually trained with
        lookback = data['lookback']
        horizon = data['forecast_horizon']

        if (lookback, horizon) != (cfg['lookback'], cfg['forecast_horizon']):
            st.info("Sidebar settings changed since the last run — press **Train model** to apply them.",
                    icon=":material/info:")

        display_metrics(metrics, baseline_metrics, latest_price, forecast,
                        trend_analysis, lookback, horizon, latest_date=data.get('latest_date'))

        tab_fc, tab_perf, tab_train, tab_wf, tab_info = st.tabs(
            ["📈 Forecast", "🏁 Performance", "🧠 Training", "🔁 Walk-forward", "📖 Methodology"]
        )
        with tab_fc:
            render_forecast_tab(data, forecast, latest_price, trend_analysis, lookback, horizon)
        with tab_perf:
            render_performance_tab(metrics, baseline_metrics)
        with tab_train:
            render_training_tab(st.session_state['model_result'], data)
        with tab_wf:
            render_walkforward_tab()
        with tab_info:
            display_model_info(lookback, horizon)
    else:
        render_empty_state()
        st.write("")
        st.write("")
        display_model_info(cfg['lookback'], cfg['forecast_horizon'])

    # Footer
    st.markdown("""
    <div class='footer'>
    Carbon Credit Price &amp; Volatility Forecaster · College Mini Project ·
    Data: Yahoo Finance (delayed daily) · Model: BiLSTM with leakage-safe evaluation
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
