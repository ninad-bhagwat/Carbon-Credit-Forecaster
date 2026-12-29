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
- Light and dark themes (.streamlit/config.toml + injected CSS), switchable from the sidebar
- Market explorer, KPI cards with sparklines, tabbed results, interactive Plotly charts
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
from data_loader import (
    prepare_data, inverse_transform_predictions, download_data, download_energy_features, align_and_merge_data
)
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
from landing import render_landing

# Configure logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# ==================== DESIGN TOKENS ====================

# Same roles in both modes. Series colours (history / model / energy) were picked per mode so
# they stay distinguishable for colour-blind viewers on that mode's card background.
THEMES = {
    "dark": {
        "bg": "#0a100e",
        "surface": "#111a17",
        "surface_2": "#16221e",
        "border": "#1f2e29",
        "text": "#e6efe9",
        "muted": "#8aa39a",
        "faint": "#78918a",
        "accent": "#34d399",      # emerald - buttons, highlights, positive
        "accent_2": "#10b981",
        "on_accent": "#04221a",
        "title_end": "#7dd3fc",
        "warn": "#fbbf24",
        "danger": "#f87171",
        "history": "#338ced",     # blue - observed carbon price
        "model": "#00a888",       # teal - BiLSTM / forecast
        "energy": "#e76624",      # orange - Brent, secondary series
        "neutral": "#5d746b",     # baselines
        "grid": "#1d2a26",
        "mid": "#26332f",         # "no change" midpoint of the heatmap
        "shadow": "0 1px 2px rgba(0,0,0,.3)",
    },
    "light": {
        "bg": "#f3f8f5",
        "surface": "#ffffff",
        "surface_2": "#eaf3ee",
        "border": "#cbdcd4",
        "text": "#10231c",
        "muted": "#4b635a",
        "faint": "#5f776d",
        "accent": "#047857",
        "accent_2": "#059669",
        "on_accent": "#ffffff",
        "title_end": "#1d6fc4",
        "warn": "#92580a",
        "danger": "#c02a2a",
        "history": "#257de0",
        "model": "#00996f",
        "energy": "#e0601c",
        "neutral": "#8fa39a",
        "grid": "#e3ece7",
        "mid": "#edf1ef",
        "shadow": "0 1px 2px rgba(16,35,28,.05), 0 8px 24px rgba(16,35,28,.06)",
    },
}

# The theme toggle component below reruns the script on every switch, so this follows the page.
THEME = "light" if st.context.theme.type == "light" else "dark"
COLORS = THEMES[THEME]


def alpha(color, opacity):
    """'#rrggbb' -> 'rgba(r,g,b,opacity)'."""
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{opacity})"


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
        radial-gradient(1200px 500px at 85% -10%, {alpha(COLORS['accent'], 0.08)}, transparent 60%),
        radial-gradient(900px 400px at -10% 0%, {alpha(COLORS['history'], 0.05)}, transparent 60%),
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
    background: linear-gradient(135deg, {COLORS['accent']}, {COLORS['accent_2']});
    box-shadow: 0 6px 20px {alpha(COLORS['accent'], 0.25)};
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
    background: linear-gradient(135deg, {COLORS['surface']}, {alpha(COLORS['accent'], 0.10)}), {COLORS['surface']};
    border:1px solid {COLORS['border']}; margin-bottom:1.4rem;
}}
.hero::after {{
    content:""; position:absolute; right:-80px; top:-80px; width:320px; height:320px; border-radius:50%;
    background: radial-gradient(circle, {alpha(COLORS['accent'], 0.18)}, transparent 65%);
}}
.hero-eyebrow {{
    display:inline-flex; align-items:center; gap:.45rem; font-size:.72rem; font-weight:600;
    letter-spacing:.1em; text-transform:uppercase; color:{COLORS['accent']};
}}
.live-dot {{ width:7px; height:7px; border-radius:50%; background:{COLORS['accent']};
    box-shadow:0 0 0 4px {alpha(COLORS['accent'], 0.18)}; }}
.hero h1 {{ font-size:2.1rem; font-weight:800; margin:.45rem 0 .35rem; padding:0; color:{COLORS['text']}; }}
.hero h1 span {{
    background: linear-gradient(90deg, {COLORS['accent']}, {COLORS['title_end']});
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
.chip.warn {{ color:{COLORS['warn']}; border-color:{alpha(COLORS['warn'], 0.3)}; background:{alpha(COLORS['warn'], 0.06)}; }}

/* ---------- KPI cards ---------- */
.kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:1rem; margin:.2rem 0 1.4rem; }}
.kpi {{
    position:relative; padding:1.1rem 1.2rem; border-radius:14px; display:flex; flex-direction:column;
    background:{COLORS['surface']}; border:1px solid {COLORS['border']};
    box-shadow:{COLORS['shadow']}; overflow:hidden; animation: rise .45s ease both;
    transition: border-color .2s ease, transform .2s ease;
}}
.kpi:hover {{ border-color:{alpha(COLORS['accent'], 0.35)}; transform:translateY(-3px); }}
.kpi:nth-child(2) {{ animation-delay:.06s; }} .kpi:nth-child(3) {{ animation-delay:.12s; }} .kpi:nth-child(4) {{ animation-delay:.18s; }}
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
.badge.pos {{ background:{alpha(COLORS['accent'], 0.12)}; }}
.badge.neg {{ background:{alpha(COLORS['danger'], 0.12)}; }}
.badge.neu {{ background:{alpha(COLORS['warn'], 0.12)}; }}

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
.cmp tr.hl td {{ background:{alpha(COLORS['accent'], 0.06)}; }}
.cmp td.num {{ font-family:'JetBrains Mono', monospace; font-size:.83rem; }}
.cmp .best {{ color:{COLORS['accent']}; font-weight:700; }}
.cmp .desc {{ color:{COLORS['muted']}; font-size:.78rem; }}

/* ---------- Verdict banner ---------- */
.verdict {{ display:flex; gap:.9rem; align-items:flex-start; padding:1rem 1.2rem; border-radius:12px; margin-top:1rem; }}
.verdict.good {{ background:{alpha(COLORS['accent'], 0.08)}; border:1px solid {alpha(COLORS['accent'], 0.3)}; }}
.verdict.bad  {{ background:{alpha(COLORS['danger'], 0.08)}; border:1px solid {alpha(COLORS['danger'], 0.3)}; }}
.verdict .v-icon {{ font-size:1.3rem; line-height:1; }}
.verdict .v-title {{ font-weight:700; }}
.verdict .v-body {{ color:{COLORS['muted']}; font-size:.86rem; margin-top:.15rem; }}

/* ---------- Empty state ---------- */
.steps {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:1rem; margin-top:.4rem; }}
@media (max-width: 900px) {{ .steps {{ grid-template-columns:1fr; }} }}
.step {{ padding:1.3rem; border-radius:14px; background:{COLORS['surface']}; border:1px solid {COLORS['border']}; }}
.step-n {{ width:30px; height:30px; border-radius:8px; display:grid; place-items:center; font-weight:700; font-size:.85rem;
    background:{alpha(COLORS['accent'], 0.14)}; color:{COLORS['accent']}; margin-bottom:.8rem; }}
.step-t {{ font-weight:700; margin-bottom:.3rem; }}
.step-d {{ color:{COLORS['muted']}; font-size:.86rem; line-height:1.5; }}
.cta {{ margin-top:1.2rem; padding:1rem 1.2rem; border-radius:12px; border:1px dashed {alpha(COLORS['accent'], 0.4)};
    color:{COLORS['muted']}; font-size:.9rem; background:{alpha(COLORS['accent'], 0.04)}; }}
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
    background: linear-gradient(135deg, {COLORS['accent']}, {COLORS['accent_2']}); color:{COLORS['on_accent']}; border:none; font-weight:700;
    box-shadow: 0 8px 22px {alpha(COLORS['accent'], 0.22)};
}}
.stButton > button[kind="primary"]:hover {{ filter:brightness(1.07); color:{COLORS['on_accent']}; }}

/* ---------- Sparklines, hero waves, pipeline ---------- */
.spark {{ display:block; width:calc(100% + 2.4rem); height:44px; flex:none; margin:auto -1.2rem -1.1rem; padding-top:.7rem; box-sizing:content-box; }}
.spark .line {{ fill:none; stroke-width:2; vector-effect:non-scaling-stroke; stroke-linejoin:round; }}
.hero > *:not(.waves) {{ position:relative; z-index:1; }}
.waves {{ position:absolute; left:0; bottom:0; width:200%; height:64%; pointer-events:none; opacity:.55;
    animation: drift 26s linear infinite; }}
.flow {{ display:grid; grid-template-columns:repeat(5, minmax(0,1fr)); gap:1.5rem; margin:.4rem 0 1.4rem; }}
.flow-step {{ position:relative; padding:1rem; border-radius:14px; background:{COLORS['surface']};
    border:1px solid {COLORS['border']}; box-shadow:{COLORS['shadow']}; transition: transform .2s ease, border-color .2s ease; }}
.flow-step:hover {{ transform:translateY(-3px); border-color:{COLORS['accent']}; }}
.flow-step:not(:last-child)::after {{ content:"→"; position:absolute; right:-1.2rem; top:50%; transform:translateY(-50%);
    color:{COLORS['accent']}; font-weight:700; }}
.flow-i {{ font-size:1.35rem; }}
.flow-t {{ font-weight:700; font-size:.9rem; margin:.3rem 0 .15rem; color:{COLORS['text']}; }}
.flow-d {{ font-size:.78rem; line-height:1.45; color:{COLORS['muted']}; }}
@media (max-width: 900px) {{
    .flow {{ grid-template-columns:1fr; }}
    .flow-step:not(:last-child)::after {{ content:"↓"; right:auto; left:50%; top:auto; bottom:-1.4rem; transform:none; }}
}}
div[data-testid="stPlotlyChart"] {{ background:{COLORS['surface']}; border:1px solid {COLORS['border']};
    border-radius:14px; overflow:hidden; box-shadow:{COLORS['shadow']}; }}
@keyframes rise {{ from {{ opacity:0; transform:translateY(10px); }} to {{ opacity:1; transform:none; }} }}
@keyframes drift {{ to {{ transform:translateX(-50%); }} }}
@media (prefers-reduced-motion: reduce) {{
    .kpi, .waves {{ animation:none; }}
    .kpi, .flow-step {{ transition:none; }}
}}

/* ---------- Footer ---------- */
.footer {{ text-align:center; color:{COLORS['faint']}; font-size:.75rem; margin-top:2.5rem; padding-top:1.2rem;
    border-top:1px solid {COLORS['border']}; }}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==================== THEME TOGGLE ====================
# Streamlit has no Python call for switching theme, but its own ⋮ menu does it live and without
# losing session state (so a trained model survives). These buttons press that menu's entries.
# If a future Streamlit renames them the toggle hides itself and the ⋮ menu still works.

THEME_TOGGLE_CSS = """
.seg { display:grid; grid-template-columns:1fr 1fr; gap:4px; padding:4px; border-radius:12px;
       background:var(--st-secondary-background-color); border:1px solid var(--st-border-color); }
button { font:600 .82rem var(--st-font); padding:.42rem 0; border:0; border-radius:9px; cursor:pointer;
         color:var(--st-text-color); background:transparent; transition:background .15s; }
button:hover { background:color-mix(in srgb, var(--st-primary-color) 14%, transparent); }
button:focus-visible { outline:2px solid var(--st-primary-color); outline-offset:1px; }
button[aria-pressed="true"] { background:var(--st-primary-color); color:var(--st-background-color); }
"""

THEME_TOGGLE_JS = """
const MENU = '[data-testid="stMainMenuButton"], [data-testid="stMainMenu"] button';
const item = (mode) => document.querySelector(`[data-testid="stMainMenuItem-theme-${mode}"]`);

async function switchTo(mode) {
    const menu = document.querySelector(MENU);
    if (!menu) return false;
    const hide = document.createElement('style');   // keep the menu from flashing open
    hide.textContent = '[data-testid="stMainMenuPopover"] { opacity:0 !important; }';
    document.head.append(hide);
    try {
        if (!item(mode)) menu.click();
        for (let i = 0; i < 40 && !item(mode); i++) await new Promise((r) => setTimeout(r, 25));
        const target = item(mode);
        if (target) target.click();
        await new Promise((r) => setTimeout(r, 60));
        if (item(mode)) menu.click();               // close it again
        await new Promise((r) => setTimeout(r, 250));
        return Boolean(target);
    } finally {
        hide.remove();
    }
}

// Streamlit restyles its widgets at once but doesn't rerun the script, so our own CSS and charts
// would stay on the old theme. Watch the page background and ask for a rerun when it flips
// (this also covers the ⋮ menu and "System" following the OS).
function pageTheme() {
    const app = document.querySelector('[data-testid="stApp"]');
    const [r, g, b] = getComputedStyle(app).color.match(/[\\d.]+/g).map(Number);
    return r + g + b > 382 ? 'dark' : 'light';      // light text means a dark page
}

// One watcher for the whole page. Streamlit reloads this script on every run, so anything kept per
// component would pile up and each copy would ask for its own rerun, which loops forever.
// It only ever reports an actual flip of the page's theme.
export default function ({ data, parentElement, setStateValue }) {
    const w = (window.__themeWatch ??= { last: data.theme });
    w.report = (mode) => setStateValue('theme', mode);
    w.timer ??= setInterval(() => {
        const now = pageTheme();
        if (now !== w.last) { w.last = now; w.report(now); }
    }, 150);
    const seg = parentElement.querySelector('.seg');
    const buttons = [...parentElement.querySelectorAll('button')];
    buttons.forEach((b) => {
        b.setAttribute('aria-pressed', String(b.dataset.mode.toLowerCase() === data.theme));
        b.onclick = async () => { if (!(await switchTo(b.dataset.mode))) seg.style.display = 'none'; };
    });
}
"""

theme_toggle = st.components.v2.component(
    "theme_toggle",
    html="""<div class="seg" role="group" aria-label="Colour theme">
        <button type="button" data-mode="Light">☀ Light</button>
        <button type="button" data-mode="Dark">☾ Dark</button></div>""",
    css=THEME_TOGGLE_CSS,
    js=THEME_TOGGLE_JS,
)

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
    'trained_ticker': None,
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


@st.cache_data(ttl=3600, show_spinner=False)
def load_market_data(ticker, years):
    """Aligned daily closes for the market explorer. Raises on failure, so errors are never cached."""
    carbon = download_data(ticker, years)
    brent, gas = download_energy_features(years)
    return align_and_merge_data(carbon, brent, gas)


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


def sparkline(values, color):
    """Small inline SVG trend line for a KPI card."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return ""
    span = (v.max() - v.min()) or 1.0
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in
                   zip(np.linspace(0, 200, len(v)), 36 - (v - v.min()) / span * 30))
    return (f"<svg class='spark' viewBox='0 0 200 40' preserveAspectRatio='none' aria-hidden='true'>"
            f"<polygon points='0,40 {pts} 200,40' fill='{alpha(color, 0.14)}'/>"
            f"<polyline class='line' points='{pts}' stroke='{color}'/></svg>")


def kpi_card(label, value, sub="", icon="", value_class="", spark=""):
    return (
        f"<div class='kpi'><div class='kpi-icon'>{icon}</div>"
        f"<div class='kpi-label'>{escape(label)}</div>"
        f"<div class='kpi-value {value_class}'>{value}</div>"
        f"<div class='kpi-sub'>{sub}</div>{spark}</div>"
    )


def render_kpis(cards):
    st.markdown(f"<div class='kpi-grid'>{''.join(cards)}</div>", unsafe_allow_html=True)


def style_fig(fig, height=440, title=None):
    """Apply the current theme's chart styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=COLORS['text']), x=0, xanchor='left',
                   y=1, yanchor='top', yref='container', pad=dict(t=16, l=16)) if title else None,
        height=height,
        template='plotly_white' if THEME == 'light' else 'plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Inter, system-ui, sans-serif", color=COLORS['muted'], size=12),
        margin=dict(l=16, r=20, t=76 if title else 44, b=16),
        modebar=dict(bgcolor='rgba(0,0,0,0)', color=COLORS['faint'], activecolor=COLORS['accent']),
        hovermode='x unified',
        hoverlabel=dict(bgcolor=COLORS['surface_2'], bordercolor=COLORS['border'],
                        font=dict(color=COLORS['text'], family="Inter")),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0,
                    bgcolor='rgba(0,0,0,0)', font=dict(color=COLORS['muted'])),
    )
    fig.update_xaxes(showgrid=False, linecolor=COLORS['border'], zeroline=False,
                     tickfont=dict(color=COLORS['faint']))
    fig.update_yaxes(gridcolor=COLORS['grid'], zeroline=False,
                     tickfont=dict(color=COLORS['faint']))
    return fig


PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}


def show_chart(fig, key):
    # theme=None: style_fig already handles both modes
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, theme=None, key=key)


# Only the open tab runs, and Streamlit forgets widgets that didn't run. Tab controls therefore take
# their default through remember(), and main() calls keep_tab_controls() to hold on to their values.
TAB_CONTROLS = ("fc_", "mkt_", "perf_", "loss_", "cfg_")   # cfg_ = sidebar, absent on the landing page


def remember(key, default):
    if key not in st.session_state:
        st.session_state[key] = default
    return key


def keep_tab_controls():
    for key in list(st.session_state):
        if str(key).startswith(TAB_CONTROLS):
            st.session_state[key] = st.session_state[key]


HISTORY_WINDOWS = {"3M": 63, "6M": 126, "1Y": 252, "All": None}   # trading days


def window_picker(label, key, default):
    """Range buttons; returns (label, number of trading days or None for everything)."""
    choice = st.segmented_control(label, list(HISTORY_WINDOWS), key=remember(key, default)) or default
    return choice, HISTORY_WINDOWS[choice]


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


@st.cache_data(show_spinner=False)
def future_trading_days(last_date, periods):
    """The next `periods` trading days after last_date (skips weekends and NYSE holidays)."""
    return pd.date_range(start=pd.Timestamp(last_date) + TRADING_DAY, periods=periods, freq=TRADING_DAY)


# ==================== CHARTS ====================

def create_business_day_forecast_chart(merged_data, forecast_prices, latest_date, latest_price, lookback,
                                       hist_days=120, error_band=None, selected_day=None):
    """
    Create Plotly chart using business days for all horizon points.

    Forecast dates are trading days (weekends and NYSE holidays skipped).
    error_band: the model's test-set RMSE per forecast day, drawn as forecast ± error.
    """
    hist_data = merged_data[['carbon_close']].tail(hist_days or len(merged_data))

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
        fillcolor=alpha(COLORS['history'], 0.08),
        hovertemplate='$%{y:.2f}<extra>Historical</extra>'
    ))

    # Forecast: bridge from the last observed price so the lines connect
    fc_x = [last_date] + list(future_dates)
    fc_y = [float(hist_data['carbon_close'].values[-1])] + list(np.asarray(forecast_prices, dtype=float))
    if error_band is not None:
        err = np.concatenate([[0.0], error_band])
        fig.add_trace(go.Scatter(x=fc_x, y=np.asarray(fc_y) + err, mode='lines', line=dict(width=0),
                                 showlegend=False, hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=fc_x, y=np.asarray(fc_y) - err, mode='lines', line=dict(width=0),
                                 fill='tonexty', fillcolor=alpha(COLORS['model'], 0.18),
                                 name='± typical test error', hoverinfo='skip'))
    fig.add_trace(go.Scatter(
        x=fc_x,
        y=fc_y,
        mode='lines+markers',
        name=f'Forecast ({len(forecast_prices)}d)',
        line=dict(color=COLORS['model'], width=2.4),
        marker=dict(size=5, color=COLORS['model'], line=dict(width=0)),
        hovertemplate='$%{y:.2f}<extra>Forecast</extra>'
    ))

    if selected_day:
        fig.add_trace(go.Scatter(
            x=[fc_x[selected_day]], y=[fc_y[selected_day]], mode='markers+text', showlegend=False, hoverinfo='skip',
            marker=dict(size=14, color=COLORS['model'], line=dict(width=3, color=COLORS['surface'])),
            text=[f"Day {selected_day}"], textposition='top center', textfont=dict(color=COLORS['text'], size=12)))

    # Shade forecast region + "today" marker
    fig.add_vrect(x0=last_date, x1=future_dates[-1], fillcolor=COLORS['model'], opacity=0.05, line_width=0)
    fig.add_vline(x=last_date, line_dash="dash", line_color=COLORS['faint'], line_width=1)
    fig.add_annotation(x=last_date, y=0.98, yref='paper', text="Last close", showarrow=False,
                       xanchor='left', yanchor='top', xshift=6,
                       font=dict(size=11, color=COLORS['muted']))

    y_all = np.concatenate([hist_data['carbon_close'].values, np.asarray(forecast_prices, dtype=float)])
    if error_band is not None:
        y_all = np.concatenate([y_all, forecast_prices - error_band, forecast_prices + error_band])
    pad = (y_all.max() - y_all.min()) * 0.12 or 1.0
    fig.update_yaxes(range=[y_all.min() - pad, y_all.max() + pad], tickprefix='$')

    return style_fig(fig, height=470)


def create_forecast_change_chart(forecast_prices, dates, latest_price, selected_day):
    """Predicted change from the last close for every forecast day; the inspected day is solid."""
    change = (np.asarray(forecast_prices, dtype=float) - latest_price) / latest_price * 100
    days = np.arange(1, len(change) + 1)
    fig = go.Figure(go.Bar(
        x=days, y=change,
        marker=dict(color=[COLORS['accent'] if c >= 0 else COLORS['danger'] for c in change],
                    opacity=[1.0 if d == selected_day else 0.45 for d in days], line=dict(width=0), cornerradius=3),
        customdata=[d.strftime('%a, %d %b') for d in dates],
        hovertemplate='Day %{x} · %{customdata}<br>%{y:+.2f}% vs last close<extra></extra>'))
    fig.update_xaxes(title=dict(text='Forecast day'))
    fig.update_yaxes(ticksuffix='%')
    fig = style_fig(fig, height=280, title='Predicted change from the last close')
    fig.update_layout(hovermode='closest', bargap=0.25)
    fig.add_hline(y=0, line_color=COLORS['faint'], line_width=1)
    return fig


METRIC_FORMATS = {"RMSE": ("$", "", ".2f"), "MAE": ("$", "", ".2f"), "MAPE": ("", "%", ".2f")}


def create_baseline_bar_chart(metrics, baseline_metrics, metric="RMSE"):
    names = ['BiLSTM', 'Naive', 'Drift', '20-day MA']
    key = metric.lower()
    vals = [metrics[key]] + [baseline_metrics[b][key] for b in ('naive', 'drift', 'ma')]
    pre, post, fmt = METRIC_FORMATS[metric]
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation='h',
        marker=dict(color=[COLORS['model']] + [COLORS['neutral']] * 3, line=dict(width=0), cornerradius=4),
        text=[f"{pre}{v:{fmt}}{post}" for v in vals], textposition='outside', cliponaxis=False,
        textfont=dict(color=COLORS['text'], size=12),
        hovertemplate=f'%{{y}}: {pre}%{{x:.4f}}{post}<extra></extra>'
    ))
    fig.update_yaxes(autorange='reversed', showgrid=False)
    fig.update_xaxes(range=[0, max(vals) * 1.3], tickprefix=pre, ticksuffix=post)
    fig = style_fig(fig, height=300, title=f'Test {metric} (lower is better)')
    fig.update_yaxes(showgrid=False)
    fig.update_xaxes(showgrid=True, gridcolor=COLORS['grid'])
    fig.update_layout(hovermode='closest', showlegend=False, bargap=0.4)
    return fig


def create_replay_chart(merged, metrics, baseline_metrics, lookback, window):
    """One held-out test window: what the model predicted vs. what then happened."""
    actual, pred = metrics['y_test_original'], metrics['y_pred']
    n, horizon = actual.shape
    # Windows slide one day at a time and the last one ends on the final row
    start = len(merged) - horizon - (n - 1 - window)
    dates = merged.index[start:start + horizon]
    before = merged['carbon_close'].iloc[start - lookback:start]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=before.index, y=before.values, name='Input window', mode='lines',
                             line=dict(color=alpha(COLORS['history'], 0.5), width=2), hovertemplate='$%{y:.2f}'))
    fig.add_trace(go.Scatter(x=dates, y=baseline_metrics['naive']['pred'][window], name='Naive', mode='lines',
                             line=dict(color=COLORS['neutral'], width=2, dash='dash'), hovertemplate='$%{y:.2f}'))
    fig.add_trace(go.Scatter(x=dates, y=actual[window], name='Actual', mode='lines',
                             line=dict(color=COLORS['history'], width=2.6), hovertemplate='$%{y:.2f}'))
    fig.add_trace(go.Scatter(x=dates, y=pred[window], name='BiLSTM', mode='lines',
                             line=dict(color=COLORS['model'], width=2.6), hovertemplate='$%{y:.2f}'))
    fig.update_yaxes(tickprefix='$')
    fig = style_fig(fig, height=400)
    fig.add_vline(x=before.index[-1], line_color=COLORS['faint'], line_width=1, line_dash='dash')
    return fig


def create_scatter_chart(metrics, day):
    """Predicted vs. actual price across all test windows, for one forecast day."""
    actual, pred = metrics['y_test_original'][:, day - 1], metrics['y_pred'][:, day - 1]
    lo, hi = float(min(actual.min(), pred.min())), float(max(actual.max(), pred.max()))
    pad = (hi - lo) * 0.05 or 1.0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo - pad, hi + pad], y=[lo - pad, hi + pad], mode='lines', name='Perfect forecast',
                             line=dict(color=COLORS['faint'], width=1, dash='dash'), hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=actual, y=pred, mode='markers', name='Test windows',
                             marker=dict(size=9, color=alpha(COLORS['model'], 0.6),
                                         line=dict(width=1, color=COLORS['surface'])),
                             hovertemplate='Actual $%{x:.2f}<br>Predicted $%{y:.2f}<extra></extra>'))
    fig.update_xaxes(title=dict(text='Actual price'), tickprefix='$')
    fig.update_yaxes(title=dict(text='Predicted price'), tickprefix='$')
    fig = style_fig(fig, height=400)
    fig.update_layout(hovermode='closest')
    return fig


def create_split_chart(data):
    """Price history coloured by the chronological train / validation / test split."""
    close = data['merged_data']['carbon_close']
    n, gap = len(close), data['forecast_horizon']
    # Same boundaries as data_loader.prepare_data (70% / 15% / rest, with a horizon-long gap)
    train_end = int(n * 0.70)
    val_start = train_end + gap
    val_end = val_start + int(n * 0.15)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=close.index, y=close.values, name='Gap (unused)', mode='lines',
                             line=dict(color=COLORS['neutral'], width=1.5), hoverinfo='skip'))
    for name, a, b, color in (("Train", 0, train_end, COLORS['history']),
                              ("Validation", val_start, val_end, COLORS['energy']),
                              ("Test", val_end + gap, n, COLORS['model'])):
        part = close.iloc[a:b]
        fig.add_trace(go.Scatter(x=part.index, y=part.values, name=name, mode='lines', line=dict(color=color, width=2.2),
                                 hovertemplate='$%{y:.2f}'))
        fig.add_vrect(x0=part.index[0], x1=part.index[-1], fillcolor=color, opacity=0.07, line_width=0)
    fig.update_yaxes(tickprefix='$')
    return style_fig(fig, height=360)


# ---------- Market explorer charts ----------

MARKET_SERIES = {   # column -> (label, colour role)
    'carbon_close': ('Carbon', 'history'),
    'brent_close': ('Brent crude', 'energy'),
    'ng_close': ('Natural gas', 'model'),
}


def create_market_chart(prices, columns, indexed):
    """Prices over time; indexed to 100 at the window start so different units share one axis."""
    fig = go.Figure()
    for col in columns:
        label, role = MARKET_SERIES[col]
        raw = prices[col]
        fig.add_trace(go.Scatter(
            x=raw.index, y=(raw / raw.iloc[0] * 100 if indexed else raw).values, customdata=raw.values,
            name=label, mode='lines', line=dict(color=COLORS[role], width=2.2),
            hovertemplate='%{y:.1f} ($%{customdata:.2f})' if indexed else '$%{y:.2f}'))
    fig = style_fig(fig, height=420)
    if indexed:
        fig.add_hline(y=100, line_color=COLORS['faint'], line_width=1)
        fig.update_yaxes(title=dict(text='Start of window = 100'))
    else:
        fig.update_yaxes(tickprefix='$')
    fig.update_layout(showlegend=True)
    return fig


def rolling_volatility(close, window=20):
    """Annualised volatility (%) of daily log returns over a rolling window."""
    return np.log(close / close.shift(1)).rolling(window).std(ddof=0) * np.sqrt(252) * 100


def create_volatility_chart(vol):
    fig = go.Figure(go.Scatter(x=vol.index, y=vol.values, mode='lines', name='20-day volatility',
                               line=dict(color=COLORS['history'], width=2), fill='tozeroy',
                               fillcolor=alpha(COLORS['history'], 0.12), hovertemplate='%{y:.1f}%<extra></extra>'))
    fig.update_yaxes(ticksuffix='%', rangemode='tozero')
    return style_fig(fig, height=320, title='Carbon volatility (20-day, annualised)')


def create_returns_chart(close):
    returns = close.pct_change().dropna() * 100
    fig = go.Figure(go.Histogram(x=returns.values, nbinsx=50, name='Days',
                                 marker=dict(color=COLORS['history'], line=dict(width=1, color=COLORS['surface'])),
                                 hovertemplate='%{x}%<br>%{y} days<extra></extra>'))
    fig.update_xaxes(title=dict(text='Daily return'), ticksuffix='%')
    fig.update_yaxes(title=dict(text='Days'))
    fig = style_fig(fig, height=320, title='How big are daily moves?')
    fig.add_vline(x=0, line_color=COLORS['faint'], line_width=1)
    fig.update_layout(hovermode='closest', showlegend=False)
    return fig


def create_monthly_heatmap(close):
    """Month-by-month carbon returns: blue = up, red = down."""
    monthly = close.resample('ME').last().pct_change().dropna() * 100
    grid = pd.DataFrame({'y': monthly.index.year, 'm': monthly.index.month, 'r': monthly.values}).pivot(
        index='y', columns='m', values='r').reindex(columns=range(1, 13)).sort_index(ascending=False)
    limit = float(np.nanpercentile(np.abs(monthly.values), 95)) or 1.0
    fig = go.Figure(go.Heatmap(
        z=grid.values, x=[pd.Timestamp(2000, m, 1).strftime('%b') for m in grid.columns], y=[str(y) for y in grid.index],
        zmin=-limit, zmax=limit, colorscale=[[0, '#dc3c3d'], [0.5, COLORS['mid']], [1, '#257de0']],
        xgap=3, ygap=3, hoverongaps=False,
        text=[["" if np.isnan(v) else f"{v:+.0f}" for v in row] for row in grid.values], texttemplate='%{text}',
        colorbar=dict(ticksuffix='%', thickness=10, outlinewidth=0),
        hovertemplate='%{x} %{y}: %{z:+.1f}%<extra></extra>'))
    fig = style_fig(fig, height=320, title='Carbon monthly returns (%)')
    fig.update_yaxes(type='category', showgrid=False)
    fig.update_layout(hovermode='closest')
    return fig


def create_correlation_chart(prices, window=60):
    returns = np.log(prices / prices.shift(1))
    fig = go.Figure()
    for col in [c for c in prices.columns if c != 'carbon_close']:
        label, role = MARKET_SERIES[col]
        corr = returns['carbon_close'].rolling(window).corr(returns[col])
        fig.add_trace(go.Scatter(x=corr.index, y=corr.values, name=label, mode='lines',
                                 line=dict(color=COLORS[role], width=2), hovertemplate='%{y:+.2f}'))
    fig.update_yaxes(range=[-1, 1])
    fig = style_fig(fig, height=320, title='Does carbon move with energy? (60-day correlation)')
    fig.add_hline(y=0, line_color=COLORS['faint'], line_width=1)
    fig.update_layout(showlegend=True)
    return fig


def create_horizon_chart(metrics):
    h_rmse = np.asarray(metrics.get('horizon_rmse', []), dtype=float).ravel()
    h_mae = np.asarray(metrics.get('horizon_mae', []), dtype=float).ravel()
    days = np.arange(1, len(h_rmse) + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=days, y=h_rmse, name='RMSE', mode='lines',
                             line=dict(color=COLORS['model'], width=2.2),
                             fill='tozeroy', fillcolor=alpha(COLORS['model'], 0.10),
                             hovertemplate='$%{y:.3f}'))
    if len(h_mae) == len(h_rmse):
        fig.add_trace(go.Scatter(x=days, y=h_mae, name='MAE', mode='lines',
                                 line=dict(color=COLORS['energy'], width=2),
                                 hovertemplate='$%{y:.3f}'))
    fig.update_xaxes(title=dict(text='Days ahead', font=dict(color=COLORS['faint'])))
    fig.update_yaxes(tickprefix='$')
    return style_fig(fig, height=300, title='Error by forecast day')


def create_loss_chart(history, log_scale=False):
    train = history.get('train_losses', [])
    val = history.get('val_losses', [])
    epochs = np.arange(1, max(len(train), len(val)) + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs[:len(train)], y=train, name='Train loss', mode='lines+markers',
                             line=dict(color=COLORS['history'], width=2.2), marker=dict(size=5)))
    fig.add_trace(go.Scatter(x=epochs[:len(val)], y=val, name='Validation loss', mode='lines+markers',
                             line=dict(color=COLORS['energy'], width=2.2), marker=dict(size=5)))
    if len(val):
        best_ep = int(np.argmin(val)) + 1
        fig.add_vline(x=best_ep, line_dash='dash', line_color=COLORS['faint'], line_width=1)
        fig.add_annotation(x=best_ep, y=0.98, yref='paper', text=f"Best epoch {best_ep}", showarrow=False,
                           xanchor='left', yanchor='top', xshift=6, font=dict(size=11, color=COLORS['muted']))
    fig.update_xaxes(title=dict(text='Epoch', font=dict(color=COLORS['faint'])), dtick=max(1, len(epochs) // 15))
    fig.update_yaxes(title=dict(text='MSE (scaled)', font=dict(color=COLORS['faint'])),
                     type='log' if log_scale else 'linear')
    return style_fig(fig, height=380)


def create_wf_chart(wf):
    folds = wf['folds']
    fig = go.Figure(go.Bar(
        x=[f"Fold {f['fold']}" for f in folds], y=[f['rmse'] for f in folds],
        marker=dict(color=COLORS['model'], line=dict(width=0), cornerradius=4),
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


def wave_path(height, cycles, phase):
    """Closed wave shape that repeats every 1200 units, so the hero animation loops without a seam."""
    x = np.arange(0, 2401, 30)
    y = 200 - height * (1 + 0.35 * np.sin(2 * np.pi * cycles * x / 1200 + phase))
    return "M0,200 " + " ".join(f"L{a},{b:.0f}" for a, b in zip(x, y)) + " L2400,200 Z"


WAVE_1, WAVE_2 = wave_path(95, 2, 0), wave_path(60, 3, 1.5)


def render_hero(ticker, lookback, horizon, years, trained):
    status = "Model ready" if trained else "Awaiting training"
    html_block(f"""
    <div class="hero{' compact' if trained else ''}">
        <svg class="waves" viewBox="0 0 2400 200" preserveAspectRatio="none" aria-hidden="true">
        <path d="{WAVE_1}" fill="{alpha(COLORS['accent'], 0.12)}"/>
        <path d="{WAVE_2}" fill="{alpha(COLORS['history'], 0.12)}"/>
        </svg>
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


@st.fragment
def render_market_explorer(prices, ticker):
    """Interactive look at the raw market data. Needs no trained model."""
    section("Market explorer", f"{escape(ticker)} with the two energy prices the model also reads. "
                               "Drag on a chart to zoom, double-click to reset.")
    c1, c2, c3 = st.columns([1.1, 1.6, 1], gap="medium", vertical_alignment="bottom")
    with c1:
        label, days = window_picker("Time range", "mkt_range", "1Y")
    available = [c for c in MARKET_SERIES if c in prices.columns]
    with c2:
        chosen = st.pills("Compare", available, selection_mode="multi", key=remember("mkt_series", available),
                          format_func=lambda c: MARKET_SERIES[c][0])
    with c3:
        indexed = st.toggle("Index to 100", key=remember("mkt_indexed", True),
                            help="Start every series at 100 so their moves can be compared")
    chosen = [c for c in available if c in (chosen or ['carbon_close'])]
    view = prices.tail(days or len(prices))

    cards = []
    for col in available:
        name, role = MARKET_SERIES[col]
        series = view[col]
        change = (series.iloc[-1] / series.iloc[0] - 1) * 100
        cards.append(kpi_card(name, f"${series.iloc[-1]:.2f}",
                              f"<span class='badge {tone_class(change)}'>{change:+.1f}%</span>over {label}",
                              spark=sparkline(series.values, COLORS[role])))
    vol = rolling_volatility(prices['carbon_close'])
    cards.append(kpi_card("Carbon volatility", f"{vol.iloc[-1]:.1f}%", "20-day, annualised",
                          spark=sparkline(vol.loc[view.index].values, COLORS['history'])))
    render_kpis(cards)

    show_chart(create_market_chart(view, chosen, indexed), "mkt_prices")
    left, right = st.columns(2, gap="medium")
    with left:
        show_chart(create_volatility_chart(vol.loc[view.index].dropna()), "mkt_vol")
        show_chart(create_monthly_heatmap(prices['carbon_close']), "mkt_months")
    with right:
        show_chart(create_returns_chart(view['carbon_close']), "mkt_returns")
        if len(available) > 1:
            show_chart(create_correlation_chart(prices[available]), "mkt_corr")
    st.caption("Volatility and daily moves follow the time range. Monthly returns and correlation use the full history.")


def display_metrics(metrics, baseline_metrics, latest_price, forecast_prices, trend_analysis,
                    lookback, horizon, latest_date=None, recent_prices=None):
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

    recent = recent_prices if recent_prices is not None else pd.Series(dtype=float)
    render_kpis([
        kpi_card("Latest price", f"${latest_price:.2f}", f"Close · {date_txt}", "💵",
                 spark=sparkline(recent.tail(60).values, COLORS['history'])),
        kpi_card(f"{horizon}-day avg forecast", f"${avg_forecast:.2f}",
                 f"<span class='badge {tone_class(price_change)}'>{price_change:+.2f} ({pct_avg:+.2f}%)</span>vs today",
                 "🔮", spark=sparkline(forecast_prices, COLORS['model'])),
        kpi_card("Forecast volatility", f"{vol_forecast:.1f}%",
                 "Annualised, from predicted daily returns", "🌊",
                 spark=sparkline(np.abs(np.diff(np.log(forecast_prices))), COLORS['model'])),
        kpi_card("Market trend", f"{trend_icon} {escape(trend)}",
                 f"<span class='badge {trend_cls}'>{pct:+.2f}%</span>day {horizon} vs today", "🧭",
                 value_class=trend_cls),
    ])


@st.fragment
def render_forecast_tab(data, forecast, latest_price, trend_analysis, lookback, horizon, horizon_rmse):
    section("Price forecast",
            f"Recent history followed by the {horizon}-trading-day forecast. Move the slider to inspect a day.")
    c1, c2, c3 = st.columns([1.1, 1.8, 1], gap="medium", vertical_alignment="bottom")
    with c1:
        _, hist_days = window_picker("History shown", "fc_range", "6M")
    with c2:
        day = st.slider("Inspect forecast day", 1, horizon, key=remember(f"fc_day_{horizon}", horizon))
    with c3:
        show_band = st.toggle("Typical error band", key=remember("fc_band", True),
                              help="Forecast ± the model's RMSE on the test set for that day. "
                                   "It shows past error size and is not a confidence interval.")
    err = np.asarray(horizon_rmse, dtype=float).ravel()
    fc_dates = future_trading_days(data['merged_data'].index[-1], horizon)
    fig = create_business_day_forecast_chart(
        data['merged_data'], forecast, data['latest_date'], latest_price, lookback,
        hist_days=hist_days, error_band=err if show_band else None, selected_day=day
    )
    show_chart(fig, "fc_main")

    price = float(forecast[day - 1])
    day_pct = (price - latest_price) / latest_price * 100
    left, right = st.columns([1, 2], gap="medium")
    with left:
        render_kpis([kpi_card(
            f"Day {day} · {fc_dates[day - 1]:%a, %d %b %Y}", f"${price:.2f}",
            f"<span class='badge {tone_class(day_pct)}'>{day_pct:+.2f}%</span>vs last close<br><br>"
            f"Typical test error on day {day}: <b>± ${err[day - 1]:.2f}</b><br>"
            f"That puts it between <b>${price - err[day - 1]:.2f}</b> and <b>${price + err[day - 1]:.2f}</b>.", "🔎")])
    with right:
        show_chart(create_forecast_change_chart(forecast, fc_dates, latest_price, day), "fc_change")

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


@st.fragment
def render_performance_tab(metrics, baseline_metrics, data):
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
    metric = st.segmented_control("Compare by", list(METRIC_FORMATS), key=remember("perf_metric", "RMSE")) or "RMSE"
    left, right = st.columns(2, gap="medium")
    with left:
        show_chart(create_baseline_bar_chart(metrics, baseline_metrics, metric), "perf_bars")
    with right:
        if len(np.asarray(metrics.get('horizon_rmse', []))):
            show_chart(create_horizon_chart(metrics), "perf_horizon")

    st.write("")
    n_windows, horizon = metrics['y_test_original'].shape
    left, right = st.columns([1.5, 1], gap="medium")
    with left:
        section("Replay a past forecast", "Slide through the test period to see what the model predicted and what happened.")
        window = n_windows
        if n_windows > 1:
            window = st.slider("Test window", 1, n_windows, key=remember(f"perf_window_{n_windows}", n_windows))
        show_chart(create_replay_chart(data['merged_data'], metrics, baseline_metrics, data['lookback'], window - 1),
                   "perf_replay")
        w_model = np.sqrt(np.mean((metrics['y_pred'][window - 1] - metrics['y_test_original'][window - 1]) ** 2))
        w_naive = np.sqrt(np.mean((baseline_metrics['naive']['pred'][window - 1]
                                   - metrics['y_test_original'][window - 1]) ** 2))
        winner = "BiLSTM was closer" if w_model < w_naive else "Naive was closer"
        st.caption(f"RMSE in this window: BiLSTM \\${w_model:.2f}, naive \\${w_naive:.2f}. {winner}.")
    with right:
        section("Predicted vs. actual", "Each dot is one test window. Dots on the dashed line are perfect forecasts.")
        day = st.slider("Forecast day", 1, horizon, key=remember(f"perf_day_{horizon}", horizon))
        show_chart(create_scatter_chart(metrics, day), "perf_scatter")


@st.fragment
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

    log_scale = st.toggle("Log scale", key="loss_log", help="Easier to see late improvements when early loss is large")
    show_chart(create_loss_chart(history, log_scale), "train_loss")

    section("How the data was split", "The model learns from Train, stops early using Validation, and is scored on Test. "
                                      "The gaps stop future prices leaking backwards.")
    show_chart(create_split_chart(data), "train_split")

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
        show_chart(create_wf_chart(wf), "wf_folds")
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
    steps = [
        ("📥", "Collect", "Daily closes for carbon, Brent and natural gas"),
        ("✂️", "Split & scale", "Chronological split, scaler fitted on training data only"),
        ("🧠", "BiLSTM", f"Reads the last {lookback} days in both directions"),
        ("🔮", "Forecast", f"Predicts the next {horizon} trading days at once"),
        ("⚖️", "Check", "Scored against naive, drift and moving average"),
    ]
    st.markdown("<div class='flow'>" + "".join(
        f"<div class='flow-step'><div class='flow-i'>{i}</div><div class='flow-t'>{escape(t)}</div>"
        f"<div class='flow-d'>{d}</div></div>" for i, t, d in steps) + "</div>", unsafe_allow_html=True)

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
        1. **Point estimates only** – No confidence intervals (the chart's error band is past test error)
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

    with sb:
        theme_toggle(key="theme_toggle", data={"theme": THEME}, on_theme_change=lambda: None)

    sb.button("Back to intro", icon=":material/arrow_back:", type="tertiary", on_click=open_view, args=(None,))

    sb.markdown("<div class='sb-section'>Market</div>", unsafe_allow_html=True)
    available_tickers = ['KRBN', 'GRN', 'KCCA']  # Valid carbon/green ETFs
    ticker = sb.selectbox(
        "Carbon ETF",
        options=available_tickers,
        key=remember("cfg_ticker", available_tickers[0]),
        help="Select carbon or green energy ETF"
    )
    sb.caption(TICKER_INFO.get(ticker, ""))
    years_data = sb.slider(
        "Years of history",
        min_value=2,
        max_value=5,  # carbon ETFs launched 2020; 5 years keeps all three tickers on the same window
        key=remember("cfg_years", 5),
        step=1,
        help="Years of daily prices to download (carbon ETFs exist since 2020)"
    )

    sb.markdown("<div class='sb-section'>Forecast window</div>", unsafe_allow_html=True)
    lookback = sb.slider(
        "Lookback (days)",
        min_value=30,
        max_value=120,
        key=remember("cfg_lookback", 60),
        step=10,
        help="Historical days for model input"
    )
    forecast_horizon = sb.slider(
        "Horizon (days)",
        min_value=10,
        max_value=60,
        key=remember("cfg_horizon", 30),
        step=10,
        help="Days to predict ahead"
    )

    sb.markdown("<div class='sb-section'>Model</div>", unsafe_allow_html=True)
    with sb.expander("Advanced parameters", icon=":material/tune:"):
        c1, c2 = st.columns(2)
        hidden_size = c1.number_input("Hidden size", min_value=16, max_value=128, step=16, key=remember("cfg_hidden", 32))
        num_layers = c2.number_input("LSTM layers", min_value=1, max_value=3, key=remember("cfg_layers", 1))
        epochs = c1.number_input("Epochs", min_value=5, max_value=50, key=remember("cfg_epochs", 15))
        batch_size = c2.number_input("Batch size", min_value=8, max_value=64, step=8, key=remember("cfg_batch", 32))
        dropout = st.slider("Dropout", min_value=0.0, max_value=0.5, step=0.05, key=remember("cfg_dropout", 0.2))
        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=2**31-1,
            key=remember("cfg_seed", 42),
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
        cache_args = (cfg['ticker'], cfg['years_data'], cfg['lookback'], cfg['forecast_horizon'])
        st.write(f"📥 Downloading {cfg['years_data']} years of {cfg['ticker']}, Brent & natural gas…")
        data, error = download_and_prepare_data(*cache_args)
        if error:
            download_and_prepare_data.clear(*cache_args)  # don't keep a failed download for an hour
            status.update(label="Could not load market data", state="error")
            st.error(f"Error loading data: {error}")
            st.info("Possible causes:\n"
                    "- Ticker not found or insufficient data\n"
                    "- Yahoo Finance temporarily unavailable\n"
                    "- Date range too short for lookback+horizon")
            return False
        st.session_state['data'] = data
        st.session_state['trained_ticker'] = cfg['ticker']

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

def open_view(name):
    """The page lives in the URL (?view=dashboard), so refresh and bookmarks keep it."""
    if name:
        st.query_params["view"] = name
    else:
        st.query_params.pop("view", None)


def show_landing():
    """Landing page. It appears at once; prices join in when the download finishes."""
    with st.container(key="landing_theme"):
        theme_toggle(key="theme_toggle", data={"theme": THEME}, on_theme_change=lambda: None)
    prices = st.session_state.get('landing_prices')
    render_landing(COLORS, prices, on_enter=lambda: open_view("dashboard"),
                   failed=st.session_state.get('landing_failed', False))
    if prices is None and not st.session_state.get('landing_failed'):
        try:
            st.session_state['landing_prices'] = load_market_data('KRBN', 5)['carbon_close']
        except Exception as e:
            logger.warning("Landing page prices unavailable: %s", e)
            st.session_state['landing_failed'] = True
        st.rerun()


def main():
    """Main Streamlit application."""

    keep_tab_controls()
    if st.query_params.get("view") != "dashboard":
        show_landing()
        return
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
                        trend_analysis, lookback, horizon, latest_date=data.get('latest_date'),
                        recent_prices=data['merged_data']['carbon_close'])

        tab_fc, tab_market, tab_perf, tab_train, tab_wf, tab_info = st.tabs(
            ["📈 Forecast", "🌍 Market", "🏁 Performance", "🧠 Training", "🔁 Walk-forward", "📖 Methodology"],
            key="results_tab", on_change="rerun"
        )
        if tab_fc.open:
            with tab_fc:
                render_forecast_tab(data, forecast, latest_price, trend_analysis, lookback, horizon,
                                    metrics['horizon_rmse'])
        if tab_market.open:
            with tab_market:
                render_market_explorer(data['merged_data'], st.session_state['trained_ticker'])
        if tab_perf.open:
            with tab_perf:
                render_performance_tab(metrics, baseline_metrics, data)
        if tab_train.open:
            with tab_train:
                render_training_tab(st.session_state['model_result'], data)
        if tab_wf.open:
            with tab_wf:
                render_walkforward_tab()
        if tab_info.open:
            with tab_info:
                display_model_info(lookback, horizon)
    else:
        render_empty_state()
        st.write("")
        try:
            with st.spinner("Loading market data…"):
                prices = load_market_data(cfg['ticker'], cfg['years_data'])
        except Exception as e:
            logger.warning("Market explorer unavailable: %s", e)
            st.info("Market charts could not load because the price download failed. Press **Refresh** to try again.",
                    icon=":material/cloud_off:")
        else:
            render_market_explorer(prices, cfg['ticker'])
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
