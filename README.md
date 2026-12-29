# Carbon Credit Price & Volatility Forecaster

A college mini project that forecasts the price of a **carbon ETF** for the next 30 trading days using a **Bidirectional LSTM (BiLSTM)** neural network, and checks honestly whether that forecast is any better than simple rules of thumb. Everything is shown in an interactive **Streamlit** dashboard.

> **Read this file first.** It is the reference for how the project works. The other documents build on it:
>
> | File | What it is for |
> |---|---|
> | `00_START_HERE.md` | Map of all documents and the order to read them |
> | `README.md` (this file) | How the whole project works, from data to dashboard |
> | `CODE_WALKTHROUGH.md` | Every file and every function, explained in plain language |
> | `VIVA_AND_PRESENTATION.md` | Presentation script and viva questions with answers |
> | `PROJECT_SUMMARY.md` | Current status, latest results, and the history of bug fixes |
> | `QUICK_START.txt` | Commands only: install, run, test |
> | `../Dashboard_Presentation_Guide.pdf` | Every word on the dashboard, with screenshots |

---

## 1. The idea in one paragraph

Companies in cap-and-trade schemes (EU, UK, California, RGGI) must hold a **carbon allowance** for every tonne of CO₂ they emit. Allowances are traded, so they have a market price. Ordinary investors can buy that price through **ETFs** (exchange-traded funds) such as **KRBN**. This project downloads five years of KRBN's daily closing price, together with **Brent crude oil** and **natural gas** prices (energy prices affect how much companies emit and therefore how many allowances they need). A BiLSTM reads the last **60 trading days** of all three prices and outputs a forecast for each of the next **30 trading days**. The forecast is then scored on a period the model has never seen and compared against three simple baselines.

## 2. The honest result (read this before presenting)

On the live KRBN data downloaded on 26 Dec 2026 (default settings), the held-out test results were:

| Forecaster | RMSE | MAE | MAPE |
|---|---|---|---|
| BiLSTM (our model) | $2.69 | $2.47 | 7.18% |
| Naive (repeat last price) | $1.47 | $1.12 | 3.34% |
| Drift (extend last day's change) | $5.61 | $4.11 | 12.20% |
| 20-day moving average | **$1.20** | **$0.98** | **2.92%** |

Directional accuracy of the BiLSTM: **50%** (no better than a coin flip). Walk-forward validation (5 folds): mean RMSE **$3.22 ± $2.01**.

**So the BiLSTM does not beat the simple baselines on this data.** That is a normal and well-known result for daily financial prices, which behave close to a *random walk* (tomorrow's best guess is today's price). The value of this project is that it **measures this honestly** instead of claiming success: no data leakage, three baselines, and walk-forward validation. Section 10 explains why the model loses and what would improve it.

Numbers change every time you run the app, because new market data arrives every day and training has some randomness. Always quote the numbers on screen during the demo.

> Older versions of these documents claimed the model was "30% better than the baseline". That claim came from a **bug**: the baselines were converted back to dollars with the wrong formula, which made them look far worse than they were. It was fixed in December 2026 (see `PROJECT_SUMMARY.md`, Fix history).

---

## 3. Technology

| Part | Library | Used for |
|---|---|---|
| Neural network | PyTorch (`torch`) | BiLSTM model, training loop |
| Data download | `yfinance` | Daily prices from Yahoo Finance |
| Data handling | `pandas`, `numpy` | Tables, dates, arrays |
| Scaling and metrics | `scikit-learn` | `MinMaxScaler`, RMSE, MAE |
| Dashboard | Streamlit (≥ 1.66) | The web app |
| Charts | Plotly | Interactive charts |
| Tests | `pytest` | Automated correctness tests |
| Optional | `arch`, `statsmodels`, `matplotlib` | GARCH helper (not shown in app), extras |

Tested with Python 3.13, Streamlit 1.66, PyTorch 2.13 (CPU), Plotly 7.1 on Windows 11. No GPU is needed.

## 4. Files

```
carbon-forecaster/
├── app.py                    Streamlit dashboard (the user interface)
├── landing.py                Interactive landing page that opens the dashboard
├── data_loader.py            Download, align, split, scale, make windows
├── model.py                  BiLSTM, training, evaluation, baselines, forecast, walk-forward
├── config.py                 Default settings as Python dataclasses (used by tests)
├── requirements.txt          Python packages to install
├── .streamlit/config.toml    Dashboard themes (light and dark) and Streamlit settings
├── test_app.py               End-to-end smoke test (needs internet)
├── test_correctness.py       Offline pytest suite: leakage, baselines, model, metrics
├── test_loader_offline.py    Offline pytest suite: data pipeline with fake data
├── test_yfinance_multiindex.py  Offline pytest suite: Yahoo column format and date joins
└── *.md / *.txt              Documentation
```

`CODE_WALKTHROUGH.md` explains every function in these files.

## 5. Install and run (Windows PowerShell)

```powershell
cd "D:\Clg Academics\New_Mini_Project\carbon-forecaster"
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at http://localhost:8501. If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

To run the tests:

```powershell
python -m pytest -q test_correctness.py test_loader_offline.py test_yfinance_multiindex.py
```

Expected: **31 passed**. These tests use synthetic data, so they work offline. `python test_app.py` is a separate end-to-end check that downloads real data.

---

## 6. How the data is prepared (`data_loader.py`)

Step by step, with the real numbers from the 26 Dec 2026 KRBN run:

1. **Download.** Daily closing prices for the chosen ETF (KRBN, GRN or KCCA), Brent crude futures (`BZ=F`) and natural gas futures (`NG=F`) for the last 5 years. KRBN gave **1,254 trading days** (28 Dec 2021 → 24 Dec 2026).
2. **Align.** Energy futures and the ETF do not trade on exactly the same days. All three are joined on the **ETF's trading calendar** (a *left join*). If oil or gas has no price on a day the ETF traded, the previous day's price is carried forward (**forward fill**); a gap at the very start is filled backwards (**backward fill**).
3. **Split chronologically, before anything else.**
   - Train: first 70% of days → rows 0–876 (877 days)
   - Gap of 30 days (the forecast horizon) → skipped
   - Validation: next 15% → 188 days
   - Gap of 30 days → skipped
   - Test: everything after → 129 days (the most recent ~6 months)

   The gaps make sure that no 30-day target in one part overlaps the next part.
4. **Scale.** A `MinMaxScaler` is **fitted on the training rows only** and then applied to all three parts. It maps each feature to 0–1 using the training minimum and maximum: `scaled = (x − min) / (max − min)`. Validation and test values can therefore fall outside 0–1 (for example if prices later go above the training maximum). That is expected and correct: fitting on all data would leak future information into training.
5. **Make windows (sequences).** A sliding window turns the table into training examples. Each example has:
   - **Input X**: 60 consecutive days × 3 features (carbon, Brent, gas) → shape `(60, 3)`
   - **Target y**: the next 30 days of the **carbon price only** → shape `(30,)`

   The window moves forward one day at a time. KRBN gave **788 training, 99 validation and 40 test windows**. Each part makes `rows − 60 − 30 + 1` windows.
6. **Remember the latest window.** The last 60 days of data are kept to make the real future forecast.

## 7. The model (`model.py`)

```
Input: 60 days × 3 features
   ↓
Bidirectional LSTM, 32 hidden units per direction
   (forward LSTM reads day 1→60, backward LSTM reads day 60→1)
   ↓
Final hidden state of each direction, joined → 64 numbers
   ↓
Fully connected layer 64 → 64, ReLU activation
   ↓
Dropout 0.2 (training only)
   ↓
Fully connected layer 64 → 30
   ↓
Output: 30 scaled prices (day 1 … day 30)
```

- **Trainable parameters:** 15,582 (9,472 in the BiLSTM, 4,160 in the first dense layer, 1,950 in the output layer).
- **All 30 days are predicted at once** (a "multi-output" or "direct" forecast), not one day at a time.
- **Why bidirectional?** Both directions read the *same 60 past days*; the backward pass does **not** see the future. Reading the window in both directions gives the network two summaries of the recent past (one that ends on the most recent days, one that ends on the oldest), which can help it pick out patterns. Nothing from after "today" is used.
- **Dropout** randomly switches off 20% of the dense layer's outputs during training so the network cannot rely on any single path (reduces overfitting). With one LSTM layer, PyTorch applies no dropout inside the LSTM itself.

### Training

| Setting | Value | Meaning |
|---|---|---|
| Loss | Mean Squared Error (MSE) on scaled prices | Average of squared errors, all 30 days |
| Optimizer | Adam, learning rate 0.001 | Adjusts every weight after each batch |
| Batch size | 32 | Windows processed together per update |
| Max epochs | 15 | Full passes over the training windows |
| Early stopping | patience 5 | Stop if validation loss has not improved for 5 epochs |
| Best weights | restored | After stopping, go back to the epoch with the lowest validation loss |
| Seed | 42 | Fixes NumPy/PyTorch randomness for repeatable runs |

Training windows are **shuffled into random batches**. That is safe: the split itself is chronological, each window keeps its days in order, and shuffling only changes which windows are grouped together in a batch.

In the 26 Dec run, the best validation loss was at **epoch 3**, training stopped at epoch 8, and the epoch-3 weights were restored.

## 8. How the model is judged

All scores are computed on the **test windows** (the most recent period, never used for training or early stopping), after converting predictions back to dollars.

| Metric | Formula | Meaning |
|---|---|---|
| **RMSE** | √ mean((actual − predicted)²) | Typical error in dollars; big misses count extra |
| **MAE** | mean(\|actual − predicted\|) | Average error in dollars |
| **MAPE** | mean(\|actual − predicted\| / actual) × 100 | Average error as a % of the price |
| **Directional accuracy** | % of forecast days where the predicted move (up/down from the last known price) has the same sign as the real move | 50% ≈ coin flip |
| **Error by forecast day** | RMSE and MAE for day 1, day 2, … day 30 separately | Shows how error grows with distance |

Each metric is averaged over all test windows × all 30 days (40 × 30 = 1,200 predictions in the 26 Dec run).

### The three baselines

| Baseline | Rule | Why it matters |
|---|---|---|
| **Naive** | Every future day = the last known price | The standard benchmark. A model that can't beat "no change" adds nothing. |
| **Drift** | Take the change between the last two days and continue it in a straight line | Tests whether simple momentum works. One big daily jump makes it badly wrong 30 days out. |
| **20-day MA** | Every future day = the average of the last 20 days | A smoothed version of naive; less sensitive to one noisy day. |

The dashboard's verdict banner compares the BiLSTM with **naive**: `improvement = (naive RMSE − model RMSE) / naive RMSE × 100`. A negative value means the model is worse.

### Walk-forward validation (the **Validate** button)

One test period can be lucky or unlucky. Walk-forward validation repeats the test 5 times on different periods:

- All windows are split into 6 equal blocks (154 windows each in the 26 Dec run).
- Fold 1 trains on block 1 and tests on block 2; fold 2 trains on blocks 1–2 and tests on block 3; … fold 5 trains on blocks 1–5 and tests on block 6 (an *expanding window*).
- Inside each fold, the last 15% of the training part is held out for early stopping (patience 3), and 30 windows are thrown away (**purged**) before the validation part and before the test block so overlapping targets cannot leak.
- The app reports mean ± standard deviation of RMSE, MAE and MAPE across folds. A large ± means performance depends heavily on the period.

## 9. The future forecast and the summary cards

After evaluation, the model is fed the **latest 60 days** and outputs prices for the next 30 **trading days**. Dates skip weekends and US market holidays (NYSE calendar: New Year, MLK Day, Presidents Day, Good Friday, Memorial Day, Juneteenth, 4 July, Labor Day, Thanksgiving, Christmas).

| Card | How it is calculated |
|---|---|
| **Latest price** | Last closing price in the data |
| **30-day avg forecast** | Mean of the 30 forecast prices; the badge shows the difference from today in $ and % |
| **Forecast volatility** | Standard deviation of the forecast's daily log-returns `ln(Pₜ/Pₜ₋₁)`, × √252 × 100 → an **annualised %**. It measures how jagged the predicted path is, **not** a confidence interval. |
| **Market trend** | **Bullish** if the day-30 forecast is above today's price, **Bearish** if below. The % is `(day-30 price − today) / today × 100`. |

Forecast tab extra cards: **Forecast low / high** (min and max of the 30 values), **Day 30 price**, **Range** (high − low, also as % of today's price).

These numbers describe what the model predicts. Given section 2, they are not reliable trading signals.

## 10. Why the model loses, and how it could improve

- **Prices are close to a random walk.** Day-to-day changes are mostly noise, so "tomorrow ≈ today" is very hard to beat.
- **The model predicts the price level from scratch.** If its first-day guess is off by $2, the whole 30-day path is off by about $2. The naive baseline starts *exactly* at today's price.
- **Small data.** ~1,250 days → 788 training windows, and those windows overlap heavily, so there are far fewer *independent* examples than it seems.
- **Regime change.** Validation and test periods can sit outside the training price range, where a model trained on 0–1 scaled values extrapolates poorly.

Ideas that would likely help (not implemented): predict the **change from the last price** instead of the level (so the starting point is the naive forecast); predict returns (`target_mode='return'` exists in `data_loader.py` but is not used by the app); add more years or more instruments; report probability ranges (quantile loss, Monte Carlo dropout); tune hyperparameters on walk-forward folds.

## 11. How data leakage is prevented

*Data leakage* means information from the future sneaks into training, making test scores look better than they would be in real life.

1. **Chronological split**: train on the past, validate on later data, test on the most recent data.
2. **Gaps between splits** of one horizon (30 days), so a target window never crosses into the next split.
3. **Scaler fitted on training rows only.**
4. **Early stopping uses validation data, never test data.**
5. **Walk-forward folds purge** 30 windows at each boundary and early-stop on their own validation block.
6. **Baselines use only information available at the end of each input window.**

These are checked by automated tests (`TestDataLeakage`, `TestBaselineScaling`, `TestEarlyStopping` in `test_correctness.py`).

## 12. Limitations

- Educational project: **not financial advice**. Do not trade with it.
- No uncertainty bands: the forecast is a single line.
- Uses only three price series; no news, policy or supply information.
- Carbon ETFs exist only since 2020, so history is short.
- Yahoo Finance data can have gaps or late corrections.
- `GRN` is an exchange-traded *note* (a bond-like product), not a fund; it is treated the same way here.

## 13. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Activate the venv (`.\venv\Scripts\Activate.ps1`), then `pip install -r requirements.txt` |
| "Could not load market data" | Check internet; Yahoo Finance may be briefly down. Click **Refresh**, then **Train model** again |
| Port 8501 in use | `streamlit run app.py --server.port 8502` |
| Crash with `UnicodeEncodeError` in a console | Fixed (console prints are ASCII now). If it appears, set `$env:PYTHONIOENCODING = "utf-8"` |
| Old results after changing sliders | Sliders don't retrain. Click **Train model** again; a blue notice reminds you |
| "Train a model first" when clicking Validate | Walk-forward reuses the downloaded data; train once first |

## 14. Glossary (short)

- **ETF**: a fund traded on a stock exchange like a share. **ETN**: a similar product that is a bank's debt note.
- **Trading day**: a day the US stock market is open (~252 per year).
- **Lookback**: how many past days the model reads (60).
- **Horizon**: how many future days it predicts (30).
- **Window / sequence**: one training example (60 days in → 30 days out).
- **Epoch**: one pass through all training windows.
- **Batch**: group of windows used for one weight update.
- **Validation loss**: error on the validation windows; used to stop training.
- **Overfitting**: learning noise in the training data so that new data is predicted badly.
- **Log-return**: `ln(today / yesterday)`, roughly the % change.
- **Annualised volatility**: daily standard deviation × √252.

The full glossary of dashboard terms is in `../Dashboard_Presentation_Guide.pdf`.
