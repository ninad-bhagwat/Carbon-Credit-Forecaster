# Start Here

**Carbon Credit Price & Volatility Forecaster**: a college mini project. A Bidirectional LSTM forecasts the next 30 trading days of a carbon ETF (KRBN by default) from the last 60 days of carbon, oil and gas prices, and an honest evaluation compares it with simple baselines. Everything runs in a Streamlit dashboard.

## Run it (5 minutes)

```powershell
cd "D:\Clg Academics\New_Mini_Project\carbon-forecaster"
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

In the browser: click **Train model** (under a minute), then **Validate** for walk-forward results (a few minutes).

Check the code: `python -m pytest -q test_correctness.py test_loader_offline.py test_yfinance_multiindex.py` → 31 passed.

## What to read, in order

| # | File | Time | You will be able to explain |
|---|---|---|---|
| 1 | `README.md` | 25 min | The whole pipeline: data, split, scaling, windows, model, training, metrics, baselines, walk-forward, forecast cards, limitations |
| 2 | `../Dashboard_Presentation_Guide.pdf` | 30 min | Every label, number, button and chart on the dashboard, with screenshots and a demo script |
| 3 | `CODE_WALKTHROUGH.md` | 30 min | Every file and function, and what happens when each button is clicked |
| 4 | `VIVA_AND_PRESENTATION.md` | 40 min | A 6-minute presentation script and 40 viva questions with answers |
| 5 | `PROJECT_SUMMARY.md` | 10 min | Current status, latest numbers, and every bug that was fixed |
| — | `QUICK_START.txt` | — | Commands only |

The `.md`/`.txt` files in the parent folder (`../REFACTOR_SUMMARY.md` etc.) are **historical change logs from October 2026**. Read them only for history; where they disagree with the files above, the files above are correct.

## The one thing to know before presenting

With correct evaluation, **the BiLSTM does not beat the naive "repeat the last price" forecast** on current KRBN data (test RMSE $2.69 vs $1.47 on 26 Dec 2026). That is a normal result for daily financial prices. Earlier documents said the model was "30% better"; that came from a baseline scaling bug fixed in December 2026. The project's strength is the leakage-safe pipeline and the honest evaluation. See `VIVA_AND_PRESENTATION.md` Q31–Q34.

## Not financial advice

Educational project only. Do not trade with it.
