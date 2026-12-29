# Code Walkthrough: every file and every function

This document explains the code in plain language, file by file, in the order the program actually runs. Read `README.md` first for the big picture. Line numbers are approximate; search for the function name if they shift.

---

## 0. What happens when you click "Train model"

```
app.py  main()
  └─ render_sidebar()                    read all sidebar settings
  └─ run_training(cfg)
       ├─ download_and_prepare_data()     (cached 1 hour)
       │    └─ data_loader.prepare_data()
       │         ├─ download_data()                  ETF prices
       │         ├─ download_energy_features()       Brent + gas prices
       │         ├─ align_and_merge_data()           one table, ETF calendar
       │         ├─ chronological split + gaps
       │         ├─ MinMaxScaler fitted on train only
       │         └─ create_sequences() ×3            60-day in → 30-day out windows
       ├─ model.create_and_train_model()
       │    ├─ BiLSTMModel(...)
       │    └─ ModelTrainer.train()                  epochs, early stopping, best weights
       ├─ model.evaluate_model()                     RMSE, MAE, MAPE, direction, per-day
       ├─ model.evaluate_all_baselines()             naive, drift, 20-day MA
       ├─ model.generate_forecast()                  the real next-30-day forecast
       └─ model.analyze_trend()                      trend + forecast volatility
  └─ display_metrics() + five tabs                   draw the results
```

Clicking **Validate** runs `run_walk_forward()` → `model.walk_forward_validation()` on the data already downloaded.

### How Streamlit runs code (needed to understand `app.py`)

- Streamlit runs `app.py` **from top to bottom every time you touch anything** (move a slider, click a button). This is called a *rerun*.
- A button returns `True` only during the rerun caused by clicking it.
- Results must survive reruns, so they are stored in `st.session_state` (a dictionary that lives as long as the browser tab).
- `@st.cache_data(ttl=3600)` remembers a function's result for given arguments for one hour, so the same download is not repeated. **Refresh** clears this cache.

---

## 1. `data_loader.py`: getting the data ready

### `download_data(ticker='KRBN', years=5)`
Downloads daily prices for one ticker from Yahoo Finance with `yf.download(...)`, from `today − 365×years` to today. Keeps only the **Close** column. Passes `multi_level_index=False` because newer `yfinance` versions return two-level column names like `('Close','KRBN')`; the code also flattens them if they still appear. Removes the time-zone from the dates and normalises them to midnight so different tickers' dates match. Raises a clear `ValueError` if nothing comes back.

### `download_energy_features(years=5)`
Downloads `BZ=F` (Brent crude oil futures) and `NG=F` (Henry Hub natural gas futures) the same way. If one of them fails, it returns `None` for it and the model continues with fewer features (a warning is logged).

### `align_and_merge_data(carbon_data, brent_data, ng_data)`
Builds one table with columns `carbon_close`, `brent_close`, `ng_close`:
- Uses a **left join** on the carbon ETF's dates. The ETF's trading days decide which rows exist.
- **Forward fill** (`ffill`): if oil or gas has no price on a day, use the previous day's.
- **Backward fill** (`bfill`): fills any gap at the very beginning.
- Drops any row still empty and prints how many rows and fills there were.

### `handle_missing_values(data)`
Small helper: forward fill, backward fill, drop what is left. Kept for reuse and tests.

### `create_sequences(data, lookback=60, forecast_horizon=30, mode='price', raw_prices=None)`
Turns a table of days into training examples with a **sliding window**:
```
for i in 0 … (days − lookback − horizon):
    X = data[i : i+60]            all features, 60 days      → shape (60, 3)
    y = data[i+60 : i+90, 0]      carbon price only, 30 days → shape (30,)
```
Returns arrays `X` of shape `(windows, 60, 3)` and `y` of shape `(windows, 30)`.
- `mode='price'` (used by the app): targets are scaled prices.
- `mode='return'` (not used by the app): targets are `log(future price / last price in window)`, computed from the **raw** dollar prices passed in `raw_prices`. Log-returns of 0–1 scaled numbers would be meaningless, which was a bug fixed in December 2026.

### `prepare_data(ticker, years, lookback, forecast_horizon, train_split=0.70, val_split=0.15, mode='price')`
The whole pipeline:
1. Download carbon and energy data, merge them.
2. Check there are enough rows: at least `lookback + horizon + 100`.
3. **Split by time first**: train = first 70% of rows; skip `horizon` rows; validation = next 15%; skip `horizon` rows; test = the rest.
4. **Fit `MinMaxScaler` on the training rows only**, then `transform` all three parts with it.
5. Call `create_sequences` separately on each part, so no window crosses from one part to another.
6. Keep the last `lookback` scaled rows as `latest_scaled_data` for the real forecast.

Returns a dictionary. Main keys: `X_train, y_train, X_val, y_val, X_test, y_test, scaler, merged_data, latest_date, latest_carbon_price, latest_scaled_data, lookback, forecast_horizon, n_features, n_train, n_val, n_test`.

### `inverse_transform_predictions(scaled_predictions, scaler, carbon_price_index=0)`
Converts scaled carbon predictions back to dollars. The scaler was fitted on three columns, so it can only "un-scale" three-column rows. The function builds a dummy array of zeros, puts the predictions in the carbon column, calls `scaler.inverse_transform`, and takes the carbon column back out. It checks the input is 2-D `(windows, days)` and raises a clear error otherwise.

### `reconstruct_prices_from_returns(log_returns, last_price)`
Only for return mode: `price = last_price × exp(log_return)` for each day. Each day is measured from the same last price (the returns are cumulative), so they are **not** chained day to day. This was fixed in December 2026.

---

## 2. `model.py`: the neural network and its evaluation

### `inverse_scale_carbon(scaled_values, scaler, carbon_price_index=0)`
A short exact formula for converting **only the carbon column** back to dollars:
```
dollars = (scaled − scaler.min_[0]) / scaler.scale_[0]
```
(`MinMaxScaler` stores `scale_ = 1/(max−min)` and `min_ = −min/(max−min)`, so this is the same as `scaled × (max − min) + min`.)
Used by the baselines and by directional accuracy. Before December 2026 the baselines used `scaled × scale_ + data_min_`, which is wrong and made the baselines look far worse than they were.

### `class BiLSTMModel(nn.Module)`
- `__init__`: builds
  - `self.bilstm = nn.LSTM(input_size=3, hidden_size=32, num_layers=1, batch_first=True, bidirectional=True)`
  - `self.fc1 = nn.Linear(64, 64)`, `self.fc2 = nn.Linear(64, 30)`
  - `self.dropout = nn.Dropout(0.2)`, `self.relu = nn.ReLU()`

  LSTM dropout is only active when there is more than one LSTM layer (PyTorch rule).
- `forward(x)`: `x` has shape `(batch, 60, 3)`.
  1. Run the BiLSTM; take `h_n`, the **final hidden state** of each direction: `h_n[-2]` is the forward direction (after reading day 60), `h_n[-1]` is the backward direction (after reading back to day 1).
  2. Concatenate them → 64 numbers per window.
  3. `fc1` → ReLU → dropout → `fc2` → 30 outputs.

**What is an LSTM?** A recurrent network that reads a sequence one step at a time and keeps a *cell state* (memory). Three *gates* (forget, input, output), each a small learned layer with a sigmoid, decide what to erase, what to add and what to output at each step. This lets it keep information over many steps without the vanishing-gradient problem of a plain RNN.

### `class ModelTrainer`
- `__init__(model, device, learning_rate)`: moves the model to CPU/GPU, sets `nn.MSELoss()` and `optim.Adam(lr=0.001)`, and creates empty loss lists.
- `train_epoch(train_loader)`: for every batch: `zero_grad()` → forward pass → MSE loss → `backward()` (backpropagation computes gradients) → `optimizer.step()` (updates weights). Returns the average loss.
- `validate(val_loader)`: `model.eval()` (turns dropout off), computes the loss with `torch.no_grad()` (no weight changes). Returns the average loss.
- `train(train_loader, val_loader, epochs, patience)`: runs epochs. After each epoch, if validation loss is the best so far it saves a **deep copy of the weights** and resets the patience counter; otherwise the counter goes up, and training stops when it reaches `patience`. At the end it **restores the best weights**. Returns `train_losses, val_losses, best_val_loss, best_epoch`.
- `predict(X)`: eval mode, no gradients, returns NumPy predictions.

### `create_and_train_model(data, epochs, batch_size, learning_rate, hidden_size, num_layers, dropout)`
Builds the model, wraps the arrays in PyTorch `TensorDataset`/`DataLoader` (training batches shuffled, validation not), creates a `ModelTrainer`, trains with patience 5, and returns `model, trainer, history, device, hyperparameters`.

### `evaluate_model(trainer, data)`
Predicts all test windows, converts predictions and true values to dollars, and computes:
- `rmse`, `mae`, `mape` over all windows × days
- `horizon_rmse`, `horizon_mae`: one value per forecast day (for the "Error by forecast day" chart)
- `directional_accuracy`: for each window and day, compares `sign(actual − last_observed)` with `sign(predicted − last_observed)`, where `last_observed` is the last carbon price of that window's input. Percentage that match.

### Baselines
All three use only the input window of each test window (no future data):
- `create_naive_baseline_per_window`: last price of the window, repeated 30 times.
- `create_drift_baseline_per_window`: `last + (last − second_last) × h` for h = 1…30.
- `create_ma_baseline_per_window(window=20)`: mean of the last 20 prices, repeated 30 times.
- `evaluate_all_baselines`: runs the three, checks their shapes match the targets, and returns RMSE/MAE/MAPE for each.

### `generate_forecast(trainer, latest_data, scaler, forecast_horizon)`
Adds a batch dimension to the latest 60-day window, predicts, converts to dollars. Returns 30 prices.

### Volatility helpers
- `calculate_forecast_volatility(prices)`: standard deviation of `ln(Pₜ/Pₜ₋₁)` along the forecast × √252 × 100 (annualised %). **Shown in the app.**
- `calculate_realised_volatility(prices, window=20)`: same formula on the last 20 *real* daily returns. Tested, not shown in the app.
- `calculate_garch_volatility(prices)`: fits a GARCH(1,1) model with the optional `arch` package. Not used by the app.

### `analyze_trend(latest_price, forecast_prices, uncertainty_range=None)`
`percent_change = (day-30 forecast − latest) / latest × 100`. Bullish if positive, otherwise Bearish. (A "Neutral (Uncertain)" label exists for when an uncertainty range is supplied; the app does not supply one.) Also returns average, min, max and forecast volatility.

### `walk_forward_validation(data, n_folds=5, ...)`
1. Stacks all train/val/test windows back together in time order.
2. `fold_size = total // 6`.
3. For fold k (1…5): test block = windows `[k×fold_size, (k+1)×fold_size)`. Everything before it is available, laid out as `[ train | purge 30 | validation 15% | purge 30 | test ]`.
4. Trains a fresh model (patience 3) on that fold, scores it on the test block in dollars.
5. Returns each fold's RMSE/MAE/MAPE and their mean and standard deviation. Returns `None` if no fold could run.

The horizon is always taken from the prepared data so the model's output size matches the targets.

### `if __name__ == "__main__":`
Running `python model.py` directly trains and evaluates once in the console. The app never runs this block.

---

## 3. `app.py`: the dashboard

### Top of the file
- Imports, then `COLORS` (design colours) and a large CSS string injected with `st.markdown(..., unsafe_allow_html=True)` to style cards, tables and the sidebar.
- `st.set_page_config(...)`: page title, wide layout, sidebar expanded.
- Session-state defaults: `model_trained, data, model_result, metrics, baseline_metrics, forecast, trend_analysis, wf_results`.
- `TICKER_INFO`: the full fund names shown under the ticker box.
- Some imports (`Config`, `calculate_realised_volatility`, `inverse_transform_predictions`) and `get_model_cache_dir()` are left over from earlier versions and are not used by the current screens.

### Small helpers
| Function | Does |
|---|---|
| `get_config_hash(...)` | MD5 of ticker/years/lookback/horizon/seed, first 8 characters. Shown as "Config" in the sidebar footer: a fingerprint of the settings. Nothing is saved to disk. |
| `download_and_prepare_data(...)` | Cached (1 h) wrapper around `prepare_data`; returns `(data, None)` or `(None, error text)`. |
| `validate_ticker(t)` | Rejects obviously fake or over-long tickers. |
| `tone_class(v)` | Returns `pos`/`neg`/`neu` for green/red/grey colouring. |
| `section(title, subtitle)` | Draws a section heading. |
| `kpi_card(...)`, `render_kpis(cards)` | HTML for one summary card; lays cards out in a responsive grid. |
| `style_fig(fig, ...)` | Applies the current theme's chart styling to any Plotly figure. |
| `sparkline(values, colour)` | Small trend line drawn inside a summary card. |
| `load_market_data(ticker, years)` | Cached prices for the market explorer; works before any model is trained. |
| `remember(key, default)`, `keep_tab_controls()` | Keep each tab's sliders and buttons as they were when you switch tabs (only the open tab runs). |
| `show_landing()`, `open_view(name)` | Show the landing page (`landing.py`) and switch between it and the dashboard. The page is stored in the URL as `?view=dashboard`. |
| `theme_toggle` | Light/Dark buttons in the sidebar. They press Streamlit's own ⋮ menu theme switch, then rerun the script so `THEME` and `COLORS` match. |
| `html_block(markup)` | Removes blank lines from HTML so Streamlit's Markdown doesn't turn it into a code block. |

### Trading calendar
- `NYSEHolidayCalendar`: pandas holiday rules for the US stock market's holidays.
- `TRADING_DAY = CustomBusinessDay(calendar=NYSEHolidayCalendar())`: "next business day" that skips weekends and those holidays.
- `future_trading_days(last_date, periods)`: the next N trading dates after the last data date. Used by both the chart and the forecast table.

### Charts
| Function | Chart |
|---|---|
| `create_business_day_forecast_chart` | History (3M/6M/1Y/All) and forecast as lines, a band of ± the test RMSE for each day (not a confidence interval), the inspected day, a vertical "Last close" marker |
| `create_baseline_bar_chart` | Horizontal bars: test RMSE for BiLSTM and the three baselines |
| `create_horizon_chart` | RMSE and MAE for each forecast day 1…30 |
| `create_loss_chart` | Training and validation loss per epoch, with the best epoch marked |
| `create_forecast_change_chart` | Predicted % change from the last close, per forecast day |
| `create_replay_chart` | One test window: input prices, actual, BiLSTM and naive |
| `create_scatter_chart` | Predicted vs. actual price for a chosen forecast day |
| `create_split_chart` | Price history coloured by train / validation / test |
| `create_market_chart`, `create_volatility_chart`, `create_returns_chart`, `create_monthly_heatmap`, `create_correlation_chart` | Market explorer: prices, 20-day volatility, daily moves, monthly returns, 60-day correlation with energy |
| `create_wf_chart` | RMSE per walk-forward fold with the mean as a line |

### Page sections
| Function | Shows |
|---|---|
| `render_hero(...)` | The green banner at the top (big before training, compact after) with the current ticker and window settings |
| `render_empty_state()` | Three "how it works" cards before any training |
| `display_metrics(...)` | The four summary cards: Latest price, N-day avg forecast, Forecast volatility, Market trend |
| `render_forecast_tab(...)` | Forecast chart, low/high/day-N/range cards, forecast table with CSV download |
| `render_performance_tab(...)` | Model-vs-baselines table, verdict banner, RMSE bar chart, error-by-day chart |
| `render_training_tab(...)` | Epochs run, best val loss, device, window counts, loss chart, hyperparameters |
| `render_walkforward_tab()` | Mean ± std cards, RMSE-per-fold chart, fold table, or instructions if not run yet |
| `display_model_info(...)` | Methodology tab: architecture, pipeline, leakage prevention, metric definitions, limitations |
| `render_sidebar()` | All controls; returns a `cfg` dictionary with every setting and which button was clicked |

### Actions
- `run_training(cfg)`: shows a status panel and runs download → train → evaluate → baselines → forecast → trend, saving every result in `st.session_state`. Each step has its own error message. Ends with a toast "Training complete".
- `run_walk_forward(cfg)`: runs walk-forward with the **lookback and horizon the data was prepared with** (not the current sliders) and stores the result in `wf_results`.
- `main()`:
  1. Read the sidebar.
  2. Set the NumPy/PyTorch random seeds.
  3. Draw the hero.
  4. Handle whichever button was clicked: Train → `run_training`; Refresh → clear cache and all results; Validate → warn if no data, else `run_walk_forward`.
  5. If a model is trained: show a notice if the sliders changed since training, then the summary cards and the five tabs. Otherwise: the start screen and the Methodology text.
  6. Footer.

---

## 4. `config.py`
Python **dataclasses** that hold default settings in one place:
- `DataConfig`: ticker KRBN, 5 years, lookback 60, horizon 30, splits 0.70/0.15
- `ModelConfig`: hidden 32, 1 layer, dropout 0.2, lr 0.001, batch 32, 15 epochs, patience 5, seed 42
- `EvaluationConfig`: 5 folds, baselines naive/drift/ma

`Config` combines them and can `to_dict()`, `save()`/`load()` JSON, and make an 8-character hash. The tests use it; the app reads its settings from the sidebar instead.

## 5. `.streamlit/config.toml`
Streamlit's settings file: a `[theme.light]` and a `[theme.dark]` palette (the first visit follows the system setting), the ⋮ menu that holds the theme switch, and usage statistics turned off.

## 6. Tests
Run: `python -m pytest -q test_correctness.py test_loader_offline.py test_yfinance_multiindex.py` → 31 passed.

| File / class | Checks |
|---|---|
| `test_correctness.py` `TestDataLeakagePrevention` | Scaler is fitted on training data only; no window overlaps two splits |
| `TestSequenceCreation` | Window shapes; targets are the days right after each input (no look-ahead) |
| `TestReturnMode` | Return targets and price reconstruction round-trip |
| `TestBaselines` | Naive repeats last price; drift slopes the right way; shapes match |
| `TestBaselineScaling` | All three baselines convert to dollars with the exact scaler inverse |
| `TestEarlyStopping` | The best-epoch weights are really restored |
| `TestVolatilityCalculations` | Realised volatility matches a hand-computed series; constant forecast → 0 volatility |
| `TestModelArchitecture` | Output shape `(batch, horizon)`; the readout really uses both directions |
| `TestBusinessDayDates` | Right number of forecast dates; weekends skipped |
| `TestConfigManagement` | Config defaults, hashing, save/load |
| `TestInputValidation` | Too little data raises an error; missing values are filled |
| `test_loader_offline.py` | Whole pipeline on synthetic prices (no internet); training part scaled to 0–1; inverse is exact |
| `test_yfinance_multiindex.py` | Two-level Yahoo columns are flattened; dates join correctly |
| `test_app.py` | Script (not pytest): downloads 1 year of real KRBN, trains briefly, forecasts |
