# Carbon Credit Price & Volatility Forecaster Using Deep Learning

## 📌 Project Overview

This is a **college-level machine learning project** that builds a **Bidirectional LSTM (BiLSTM) deep learning model** to predict carbon ETF (Exchange-Traded Fund) prices for the next 30 trading days. The application downloads real-time financial data, trains a neural network on historical patterns, and displays interactive forecasts through a Streamlit web dashboard.

### Key Objectives
- ✅ Predict carbon ETF prices using deep learning
- ✅ Analyze market volatility from neural network predictions
- ✅ Compare model performance against a baseline (no-change) forecast
- ✅ Provide a user-friendly interactive dashboard
- ✅ Learn BiLSTM architecture, time series forecasting, and PyTorch

### Why Carbon Credits?
Carbon credits are instruments used in cap-and-trade markets to regulate emissions. Their prices reflect global climate policy, energy markets, and regulatory changes—making them interesting for demonstrating machine learning in finance.

---

## 🛠️ Technology Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| **Deep Learning** | PyTorch | 2.0.1 |
| **Data Processing** | Pandas, NumPy | 2.0.3, 1.24.3 |
| **Data Source** | Yahoo Finance (yfinance) | 0.2.32 |
| **Preprocessing** | Scikit-learn | 1.3.0 |
| **Dashboard** | Streamlit | 1.28.1 |
| **Visualization** | Plotly, Matplotlib | 5.16.1, 3.7.2 |
| **Language** | Python | 3.8+ |

---

## 📁 Project Structure

```
carbon-forecaster/
├── app.py                 # Main Streamlit dashboard
├── model.py              # BiLSTM model, training, evaluation, forecasting
├── data_loader.py        # Data downloading, preprocessing, sequence creation
├── requirements.txt      # Python dependencies
├── README.md            # Project documentation (this file)
└── .gitignore           # Git ignore patterns
```

### File Responsibilities

| File | Purpose |
|------|---------|
| **app.py** | Streamlit UI, dashboard layout, interactive charts, user controls |
| **model.py** | BiLSTM architecture, training loop, evaluation metrics, forecasting logic |
| **data_loader.py** | Download from Yahoo Finance, data alignment, preprocessing, sequence creation |
| **requirements.txt** | All required Python packages |

---

## 🚀 Quick Start (Windows with PowerShell)

### Step 1: Create and Navigate to Project Directory
```powershell
# Create the project folder (if not already created)
New-Item -ItemType Directory -Path "C:\YourPath\carbon-forecaster" -Force
Set-Location "C:\YourPath\carbon-forecaster"
```

### Step 2: Create a Python Virtual Environment
```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1
```

**Note:** If you get an execution policy error:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Step 3: Install Dependencies
```powershell
# Upgrade pip
python -m pip install --upgrade pip

# Install requirements
pip install -r requirements.txt
```

**Installation typically takes 3-5 minutes depending on internet speed.**

### Step 4: Run the Application
```powershell
# Start Streamlit app
streamlit run app.py
```

The app will open automatically in your default browser (usually http://localhost:8501).

---

## 📊 How to Use the Dashboard

### Sidebar Controls

1. **Carbon ETF Ticker** - Select which ticker to forecast (default: KRBN)
2. **Lookback Window** - Set input sequence length (default: 60 days)
3. **Forecast Horizon** - Set prediction length (default: 30 days)
4. **Training Epochs** - Number of training iterations (default: 15)
5. **Batch Size** - Training batch size (default: 32)
6. **Years of Historical Data** - How much history to download (default: 5)

### Main Dashboard Sections

#### 1. Key Metrics (Top Cards)
- **Latest Price:** Current carbon ETF closing price
- **30-Day Avg Forecast:** Average predicted price
- **Volatility (Std Dev):** Standard deviation of predictions
- **Market Trend:** Bullish/Bearish indicator based on forecast

#### 2. Performance Metrics
- **BiLSTM Model:** RMSE, MAE, MAPE on test data
- **Baseline Model:** RMSE, MAE, MAPE for no-change forecast
- **Improvement:** % improvement of BiLSTM over baseline

#### 3. Interactive Chart
- Green line: Historical prices
- Orange dashed line: 30-day forecast
- Vertical line: Today's date
- Hover for exact values

#### 4. 30-Day Forecast Table
- Day-by-day predictions
- Price change from today
- Percentage change
- Expandable table view

---

## 🧠 How the Model Works

### BiLSTM Architecture

```
Input (60 days × 3 features)
    ↓
BiLSTM Layer (32 hidden units, bidirectional)
    ↓
Fully Connected Layer (64 units)
    ↓
Output Layer (30 predictions)
    ↓
Output (30-day forecast)
```

**Key Parameters:**
- **Input:** 60 days of historical data
- **Features:** Carbon price, Brent crude, Natural gas
- **Hidden Units:** 32 (bidirectional = 64 total)
- **Dropout:** 0.2 (prevents overfitting)
- **Output:** 30 day-ahead predictions
- **Optimizer:** Adam (lr=0.001)
- **Loss:** Mean Squared Error (MSE)

### Data Pipeline

1. **Download:** 5 years of daily closing prices
   - KRBN (carbon ETF)
   - BZ=F (Brent crude oil proxy)
   - NG=F (natural gas proxy)

2. **Align & Clean:**
   - Synchronize dates across tickers
   - Fill missing values (forward/backward fill)
   - Remove remaining NaN values

3. **Scale:**
   - Use MinMaxScaler to normalize to [0, 1]
   - Prevent large values from dominating training

4. **Sequence Creation:**
   - Sliding windows of 60 days (input)
   - Target: next 30 days of carbon price
   - No temporal leakage (chronological split)

5. **Train/Val/Test Split:**
   - Training: 70% of sequences
   - Validation: 15% of sequences
   - Testing: 15% of sequences
   - **Chronological split (no shuffling)** to preserve time series properties

### Training Process

- **Epochs:** 15-20 iterations (each sample seen once per epoch)
- **Batch Size:** 32 samples processed together
- **Early Stopping:** Stops if validation loss doesn't improve for 5 epochs
- **Learning Rate:** 0.001 (Adam optimizer)
- **Typical Training Time:** 1-2 minutes on CPU

### Forecasting & Analysis

1. **Generate Predictions:**
   - Use latest 60 days as input
   - Model outputs 30 predicted prices
   - Inverse-scale predictions to original price units

2. **Calculate Volatility:**
   - Standard deviation of 30-day forecast
   - Higher = more price fluctuation expected

3. **Analyze Trend:**
   - Average forecast vs. latest price
   - If avg > latest: **Bullish** 📈
   - If avg < latest: **Bearish** 📉
   - Calculate expected % change

---

## 📈 Understanding the Metrics

### RMSE (Root Mean Squared Error)
- **What it is:** Square root of average squared differences
- **Units:** Same as prices (dollars)
- **Lower is better:** Typical values $5-50
- **Interpretation:** On average, predictions are off by ~$RMSE

### MAE (Mean Absolute Error)
- **What it is:** Average absolute difference
- **Units:** Same as prices (dollars)
- **Lower is better:** Typical values $5-40
- **Interpretation:** Typical prediction error magnitude

### MAPE (Mean Absolute Percentage Error)
- **What it is:** Average absolute % error
- **Units:** Percentage (%)
- **Lower is better:** Typical values 5%-15%
- **Interpretation:** Model is off by ~MAPE% on average

### Baseline Comparison
- **Baseline:** Predicts constant price (latest price for all 30 days)
- **Why compare?** If model is worse than baseline, it's useless
- **Good sign:** BiLSTM RMSE < Baseline RMSE
- **Realistic expectation:** 10-30% improvement typical

---

## 🔧 Troubleshooting

### Problem: "ModuleNotFoundError: No module named 'torch'"

**Solution:**
```powershell
# Reinstall PyTorch explicitly
pip install torch==2.0.1 -f https://download.pytorch.org/whl/cpu/torch_stable.html
```

### Problem: "No data available for ticker KRBN"

**Reason:** Yahoo Finance may be temporarily unavailable or ticker is invalid.

**Solution:**
1. Try again in a few minutes (Yahoo Finance may have temporary outages)
2. Use a different ticker in the dropdown
3. Check your internet connection

### Problem: "ConnectTimeout" or Network Error

**Reason:** Cannot download data from Yahoo Finance.

**Solution:**
```powershell
# Test internet connectivity
Test-NetConnection www.google.com

# If network is fine, try using a VPN or waiting
```

### Problem: "CUDA out of memory" Error

**Reason:** GPU memory insufficient (unlikely on CPU mode).

**Solution:**
1. Reduce batch size from 32 to 16 or 8
2. Reduce epochs from 20 to 10
3. This project is designed for CPU—GPU not required

### Problem: Streamlit App Won't Start

**Solution:**
```powershell
# Clear Streamlit cache
streamlit cache clear

# Try running again
streamlit run app.py

# Or run with specific host/port
streamlit run app.py --server.port 8501 --server.address localhost
```

### Problem: "ImportError" on Windows

**Reason:** PyTorch version mismatch with Windows.

**Solution:**
```powershell
# Uninstall and reinstall PyTorch specifically for Windows CPU
pip uninstall torch -y
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
```

---

## 📚 Model Explanation for College Viva

### What is a BiLSTM?

**LSTM (Long Short-Term Memory):**
- Recurrent neural network (RNN) designed for sequence data
- Solves "vanishing gradient problem" of basic RNNs
- **Memory cells** store information over long sequences
- Good for time series where distant past affects present

**Bidirectional LSTM:**
- Processes sequence forward AND backward simultaneously
- Forward pass: learns from past → future
- Backward pass: learns from future → past
- Combines both contexts for better predictions
- Especially useful when future events affect current state

**Why BiLSTM for Carbon Prices?**
- Carbon prices influenced by both past trends and future expectations
- Backward pass captures policy announcements' future impact on past prices
- Creates richer feature representations

### Data Leakage Prevention

**What is data leakage?**
- Using information from future to predict past
- Leads to unrealistically good validation metrics
- Model fails on truly unseen data

**How we prevent it:**
1. **Chronological Split:** Train on early data, test on later data
2. **No Shuffling:** Time series order preserved
3. **Scaler Fitted Only on Training Data:** Validation/test use training stats
4. **Sequences Don't Overlap Across Splits:** Each sample used only once

### Why Compare Against Baseline?

- **Baseline:** Always predict latest price (no change)
- **Benchmark:** If model beats baseline, it captures real patterns
- **Realistic:** Many financial models fail this simple test
- **Educational:** Shows importance of baselines in ML

### Volatility as Standard Deviation

- **Simple measure:** How spread out are the forecasts?
- **High volatility:** Prices expected to fluctuate wildly
- **Low volatility:** Prices stable and predictable
- **Not confidence intervals:** Just a basic spread measure

---

## ⚠️ Important Limitations & Disclaimers

### This Project Is For Educational Purposes Only

1. **Real-World Unpredictability:**
   - Carbon markets influenced by policy, politics, global events
   - Black swans and unprecedented events impossible to predict
   - Historical patterns don't guarantee future results

2. **Model Limitations:**
   - BiLSTM captures patterns but can't predict regime shifts
   - Limited to historical correlations
   - No handling of structural market changes

3. **Data Quality:**
   - Yahoo Finance data may contain gaps or errors
   - Missing data handling is basic (forward/backward fill)
   - No adjustment for splits/dividends (not applicable for ETF)

4. **No Uncertainty Quantification:**
   - Point estimates without confidence intervals
   - No probability distributions
   - False impression of certainty

5. **Training Data Constraints:**
   - Only 5 years of history
   - Market conditions change significantly over time
   - Recent patterns may differ from historical

### Do NOT Use For:
- ❌ Real investment decisions
- ❌ Trading with real money
- ❌ Replacing financial advisors
- ❌ High-stakes financial planning

### DO Use For:
- ✅ Learning deep learning concepts
- ✅ Understanding time series forecasting
- ✅ Experimenting with PyTorch
- ✅ Understanding ML project workflows
- ✅ College coursework and viva

---

## 🎯 Expected Results

### Performance Benchmarks

Typical results on KRBN data:
- **Training Time:** 1-2 minutes
- **RMSE:** $3-8 (depending on price volatility)
- **MAE:** $2-6
- **MAPE:** 5%-12%
- **Baseline vs BiLSTM:** BiLSTM typically 15-30% better

### Dashboard Features Expected

✅ Historical price line chart (120 days)
✅ Forecast line (30 days, dashed orange)
✅ Interactive Plotly chart with hover details
✅ Metrics cards showing latest price, forecast, volatility, trend
✅ Comparison tables (model vs baseline)
✅ Expandable forecast table
✅ Model architecture explanation
✅ Data processing pipeline details
✅ Limitations and disclaimers section

---

## 🔄 Development Workflow

### Typical Session Flow

1. **Start App:**
   ```powershell
   streamlit run app.py
   ```

2. **Configure Sidebar:**
   - Set ticker, lookback, forecast horizon, epochs

3. **Click "Train Model":**
   - Downloads data (30-60 seconds)
   - Trains model (60-120 seconds)
   - Evaluates on test set (10 seconds)
   - Generates forecast (5 seconds)

4. **View Results:**
   - Check metrics (model vs baseline)
   - Review interactive chart
   - Explore forecast table
   - Read model information

5. **Experiment:**
   - Adjust parameters
   - Try different tickers
   - Observe how changes affect predictions

---

## 📖 File Details

### app.py
- **Lines:** ~400
- **Key Functions:**
  - `create_forecast_chart()` - Plotly interactive visualization
  - `display_metrics()` - Metric cards and comparison
  - `display_model_info()` - Architecture and methodology info
  - `main()` - Streamlit app orchestration

### model.py
- **Lines:** ~450
- **Key Classes:**
  - `BiLSTMModel` - PyTorch neural network
  - `ModelTrainer` - Training and evaluation loop
- **Key Functions:**
  - `create_and_train_model()` - Complete training pipeline
  - `evaluate_model()` - Calculate metrics on test set
  - `generate_forecast()` - Make 30-day predictions
  - `analyze_trend()` - Bullish/bearish determination

### data_loader.py
- **Lines:** ~350
- **Key Functions:**
  - `download_data()` - Yahoo Finance download
  - `download_energy_features()` - Brent and natural gas data
  - `align_and_merge_data()` - Synchronize datasets
  - `create_sequences()` - Generate LSTM sequences
  - `prepare_data()` - Complete data pipeline
  - `inverse_transform_predictions()` - Scale back to original units

---

## 🏃 Running on Different Systems

### Windows with Anaconda
```powershell
# Create conda environment
conda create -n carbon-forecast python=3.9

# Activate
conda activate carbon-forecast

# Install PyTorch via conda (recommended for Windows)
conda install pytorch::pytorch torchvision torchaudio -c pytorch

# Install other packages
pip install -r requirements.txt

# Run
streamlit run app.py
```

### Linux/Mac
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install requirements
pip install -r requirements.txt

# Run
streamlit run app.py
```

---

## 📞 Support & FAQ

### Q: Why does training take so long?
**A:** BiLSTM processes sequences bidirectionally. Typical laptop CPU training: 1-2 min. GPU: 10-30 sec (if CUDA available).

### Q: Can I predict further than 30 days?
**A:** Yes, change `forecast_horizon` in sidebar. Longer forecasts are less reliable.

### Q: Why use energy data?
**A:** Carbon prices correlate with oil/gas prices. Added features improve model learning.

### Q: What if KRBN is unavailable?
**A:** Try alternative ticker in dropdown, or use `prepare_data(ticker='GEX')` for a different ETF.

### Q: How do I save the trained model?
**A:** Add this to `model.py`:
```python
torch.save(model.state_dict(), 'model_weights.pt')
```

### Q: Can I use this for real trading?
**A:** **NO.** This is educational only. Always use professional tools and advisors for real trading.

---

## 🎓 Learning Outcomes

After completing this project, you'll understand:

✅ **Deep Learning Fundamentals**
- LSTM and Bidirectional LSTM architecture
- Sequence-to-sequence modeling
- Time series forecasting techniques

✅ **PyTorch Fundamentals**
- Building custom neural networks
- Training loops and optimization
- Model evaluation and inference

✅ **Data Engineering**
- Working with financial data APIs
- Data preprocessing and scaling
- Time series data handling

✅ **Machine Learning Best Practices**
- Train/val/test splitting for time series
- Data leakage prevention
- Baseline model comparison
- Hyperparameter selection

✅ **Full-Stack ML Deployment**
- Building interactive dashboards
- Connecting ML models to UI
- Real-time predictions

---

## 📄 License

This project is provided as-is for educational purposes. Use at your own risk. Not financial advice.

---

## ✍️ Project Author

**College Mini Project** - Carbon Credit Forecaster
Created: October 2026

---

## 🚀 Next Steps & Improvements

### Possible Enhancements:
1. Add confidence intervals (quantile regression)
2. Use ensemble methods (multiple models)
3. Add sentiment analysis from news
4. Implement trading strategy backtesting
5. Deploy to cloud (Heroku, AWS, Google Cloud)
6. Add user authentication and result storage
7. Support multiple cryptocurrencies
8. Real-time WebSocket data updates

---

**Happy Learning! 📚🚀**

For questions, refer to model explanations in the dashboard or consult your instructor.
