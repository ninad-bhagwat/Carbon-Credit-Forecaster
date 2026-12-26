"""
Data Loader Module
Downloads historical financial data and preprocesses it for model training.

KEY DESIGN DECISIONS:
- Data leakage prevention: Split chronologically FIRST, then fit scaler on training data only.
- Gap between splits: forecast_horizon days separate train/val/test to avoid lookahead bias.
- Return-based target: Supports both price-level and log-return forecasting modes.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
import warnings
import logging

# Configure logging instead of suppressing warnings
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# Narrow suppression of known harmless warnings only
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def download_data(ticker='KRBN', years=5):
    """
    Download historical data for a given ticker.
    
    Handles yfinance 1.7.0+ MultiIndex columns properly.
    
    Args:
        ticker (str): Ticker symbol to download
        years (int): Number of years of historical data to download
    
    Returns:
        pd.DataFrame: DataFrame with 'Close' price and tz-naive date index
    
    Raises:
        ValueError: If download fails or no data available
    """
    try:
        print(f"Downloading {ticker} data for {years} years...")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365 * years)
        
        # Download with multi_level_index=False to avoid MultiIndex columns
        data = yf.download(
            ticker, 
            start=start_date, 
            end=end_date, 
            progress=False,
            multi_level_index=False  # Key: prevents MultiIndex in newer yfinance
        )
        
        if data.empty:
            raise ValueError(
                f"No data available for {ticker}. "
                f"Columns: {list(data.columns)}, Rows: {len(data)}"
            )
        
        # Handle MultiIndex columns (fallback for versions that still create them)
        if isinstance(data.columns, pd.MultiIndex):
            # Flatten MultiIndex by taking first level (the OHLCV names)
            data.columns = data.columns.get_level_values(0)
            print(f"  Flattened MultiIndex columns: {list(data.columns)}")
        
        # Ensure we have 'Close' column
        if 'Close' not in data.columns:
            raise ValueError(
                f"'Close' column not found for {ticker}. "
                f"Available columns: {list(data.columns)}, Rows: {len(data)}"
            )
        
        # Convert index to tz-naive, normalized datetime for joining
        if data.index.tz is not None:
            data.index = data.index.tz_localize(None)
        data.index = data.index.normalize()
        
        print(f"[OK] Downloaded {len(data)} records for {ticker}")
        return data[['Close']].copy()
    
    except Exception as e:
        raise ValueError(
            f"Error downloading {ticker}: {str(e)}. "
            f"Check ticker validity and internet connection."
        )


def download_energy_features(years=5):
    """
    Download energy market proxy data (Brent crude and natural gas).
    
    Handles yfinance 1.7.0+ MultiIndex columns properly.
    
    Args:
        years (int): Number of years of historical data
    
    Returns:
        tuple: (brent_data, ng_data) DataFrames with tz-naive indexes, or (None, None) if download fails
    """
    try:
        print("Downloading energy market proxy data...")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365 * years)
        
        # Download Brent crude oil with multi_level_index=False
        print("  Downloading BZ=F (Brent crude)...")
        brent = yf.download(
            'BZ=F', 
            start=start_date, 
            end=end_date, 
            progress=False,
            multi_level_index=False
        )
        
        if brent.empty:
            logger.warning(
                "Brent data empty; proceeding with carbon data only. "
                f"Columns: {list(brent.columns)}, Rows: {len(brent)}"
            )
            return None, None
        
        # Handle MultiIndex columns
        if isinstance(brent.columns, pd.MultiIndex):
            brent.columns = brent.columns.get_level_values(0)
            print(f"    Flattened Brent columns: {list(brent.columns)}")
        
        if 'Close' not in brent.columns:
            logger.warning(
                f"Brent 'Close' column not found. "
                f"Available: {list(brent.columns)}, Rows: {len(brent)}"
            )
            return None, None
        
        # Normalize index: tz-naive, normalized datetime
        if brent.index.tz is not None:
            brent.index = brent.index.tz_localize(None)
        brent.index = brent.index.normalize()
        
        # Download natural gas with multi_level_index=False
        print("  Downloading NG=F (natural gas)...")
        ng = yf.download(
            'NG=F', 
            start=start_date, 
            end=end_date, 
            progress=False,
            multi_level_index=False
        )
        
        if ng.empty:
            logger.warning(
                "Natural gas data empty; proceeding with carbon data only. "
                f"Columns: {list(ng.columns)}, Rows: {len(ng)}"
            )
            return None, None
        
        # Handle MultiIndex columns
        if isinstance(ng.columns, pd.MultiIndex):
            ng.columns = ng.columns.get_level_values(0)
            print(f"    Flattened NG columns: {list(ng.columns)}")
        
        if 'Close' not in ng.columns:
            logger.warning(
                f"NG 'Close' column not found. "
                f"Available: {list(ng.columns)}, Rows: {len(ng)}"
            )
            return None, None
        
        # Normalize index: tz-naive, normalized datetime
        if ng.index.tz is not None:
            ng.index = ng.index.tz_localize(None)
        ng.index = ng.index.normalize()
        
        print(f"[OK] Downloaded Brent ({len(brent)} records) and NG ({len(ng)} records)")
        return brent[['Close']].copy(), ng[['Close']].copy()
    
    except Exception as e:
        logger.warning(
            f"Could not download energy data: {str(e)}. "
            f"Proceeding with carbon data only."
        )
        return None, None


def align_and_merge_data(carbon_data, brent_data=None, ng_data=None):
    """
    Align datasets by date and merge them on carbon's trading calendar.
    
    Ensures all indexes are tz-naive and normalized for proper date-based joins.
    
    Args:
        carbon_data (pd.DataFrame): Carbon ETF data (must have tz-naive normalized index)
        brent_data (pd.DataFrame): Brent crude data (optional, will be normalized)
        ng_data (pd.DataFrame): Natural gas data (optional, will be normalized)
    
    Returns:
        pd.DataFrame: Merged and aligned data with tz-naive normalized index
    """
    print("Aligning and merging data on carbon's trading calendar...")
    
    initial_rows = len(carbon_data)
    
    # Ensure carbon_data index is tz-naive and normalized
    if carbon_data.index.tz is not None:
        carbon_data = carbon_data.copy()
        carbon_data.index = carbon_data.index.tz_localize(None)
    carbon_data.index = carbon_data.index.normalize()
    
    merged = carbon_data.copy()
    merged.columns = ['carbon_close']
    
    # Add energy features if available
    if brent_data is not None:
        brent_data = brent_data.copy()
        
        # Ensure Brent index is tz-naive and normalized
        if brent_data.index.tz is not None:
            brent_data.index = brent_data.index.tz_localize(None)
        brent_data.index = brent_data.index.normalize()
        
        brent_data.columns = ['brent_close']
        merged = merged.join(brent_data, how='left')
        print(f"  After adding Brent: {len(merged)} rows")
    
    if ng_data is not None:
        ng_data = ng_data.copy()
        
        # Ensure NG index is tz-naive and normalized
        if ng_data.index.tz is not None:
            ng_data.index = ng_data.index.tz_localize(None)
        ng_data.index = ng_data.index.normalize()
        
        ng_data.columns = ['ng_close']
        merged = merged.join(ng_data, how='left')
        print(f"  After adding NG: {len(merged)} rows")
    
    # Forward fill energy data to handle missing trading days in energy markets
    na_before = merged.isna().sum().sum()
    merged = merged.ffill()  # Forward fill
    merged = merged.bfill()  # Backward fill for any leading NaNs
    na_after = merged.isna().sum().sum()
    values_filled = na_before - na_after
    
    # Remove any remaining NaN
    merged = merged.dropna()
    final_rows = len(merged)
    
    print(f"  Initial rows: {initial_rows}")
    print(f"  After alignment: {final_rows}")
    print(f"  Rows removed (no carbon data): {initial_rows - final_rows}")
    if values_filled > 0:
        print(f"  Values forward-filled for energy data: {values_filled}")
    print(f"  Index: tz-naive={merged.index.tz is None}, normalized={merged.index.is_normalized}")
    
    return merged


def handle_missing_values(data):
    """
    Handle missing values using forward fill then backward fill.
    
    Args:
        data (pd.DataFrame): Input data
    
    Returns:
        pd.DataFrame: Data with missing values handled
    """
    # Use newer pandas syntax for forward and backward fill
    data = data.ffill()  # Forward fill
    data = data.bfill()  # Backward fill
    data = data.dropna()
    return data


def create_sequences(data, lookback=60, forecast_horizon=30, mode='price', raw_prices=None):
    """
    Create sequences for LSTM training.
    
    Args:
        data (np.ndarray): Scaled data (time x features)
        lookback (int): Number of historical days to use as input
        forecast_horizon (int): Number of days to predict
        mode (str): 'price' for price-level target (default), 
                   'return' for log-return target relative to window end
        raw_prices (np.ndarray, optional): Unscaled carbon prices aligned with `data`.
            Used for 'return' mode, because log-returns of MinMax-scaled values
            (which can be ~0 or negative) are meaningless. Defaults to data[:, 0].
    
    Returns:
        tuple: (X, y) where X is input sequences and y is target sequences
    """
    X, y = [], []
    
    min_length = lookback + forecast_horizon
    price_col = np.asarray(raw_prices, dtype=float).ravel() if raw_prices is not None else data[:, 0]
    
    for i in range(len(data) - min_length + 1):
        # Input: lookback days of all features
        X_seq = data[i:i + lookback]
        X.append(X_seq)
        
        # Target: forecast_horizon days of carbon price (first feature)
        if mode == 'price':
            # Standard: predict price levels
            y_seq = data[i + lookback:i + lookback + forecast_horizon, 0]
        elif mode == 'return':
            # Log-return: predict log-returns relative to last observed price in window
            # This makes the target stationary and easier to learn
            last_price = price_col[i + lookback - 1]
            future_prices = price_col[i + lookback:i + lookback + forecast_horizon]
            # Log returns: log(future_price / last_price)
            # Avoid log(0) by clipping
            future_prices_clipped = np.clip(future_prices, 1e-8, None)
            y_seq = np.log(future_prices_clipped / (last_price + 1e-8))
        else:
            raise ValueError(f"Unknown mode: {mode}")
        
        y.append(y_seq)
    
    return np.array(X), np.array(y)


def prepare_data(ticker='KRBN', years=5, lookback=60, forecast_horizon=30, 
                 train_split=0.70, val_split=0.15, mode='price'):
    """
    Complete data preparation pipeline with proper train/val/test split.
    
    CRITICAL: Splits chronologically FIRST, then fits scaler on training data only.
    This prevents data leakage where validation/test statistics influence training.
    
    Args:
        ticker (str): Carbon ETF ticker
        years (int): Years of historical data
        lookback (int): Input sequence length (days)
        forecast_horizon (int): Forecast length (days)
        train_split (float): Fraction for training
        val_split (float): Fraction for validation
        mode (str): 'price' for price-level target, 'return' for log-return target
    
    Returns:
        dict: Dictionary containing prepared data, scalers, and metadata
    
    Raises:
        ValueError: If insufficient data for sequences
    """
    print("\n" + "="*60)
    print("DATA PREPARATION PIPELINE (with leakage prevention)")
    print("="*60 + "\n")
    
    # Download data
    carbon_data = download_data(ticker, years)
    if carbon_data is None:
        raise ValueError(f"Could not download data for {ticker}")
    
    brent_data, ng_data = download_energy_features(years)
    
    # Merge and align
    merged_data = align_and_merge_data(carbon_data, brent_data, ng_data)
    
    # Check sufficient data
    min_required = lookback + forecast_horizon + 100  # Need at least 100 samples
    if len(merged_data) < min_required:
        raise ValueError(
            f"Insufficient data: have {len(merged_data)} rows, "
            f"need at least {min_required} (lookback={lookback} + "
            f"forecast_horizon={forecast_horizon} + 100 minimum)"
        )
    
    # Extract carbon prices for reference (before scaling)
    carbon_prices = merged_data[['carbon_close']].values
    
    # ====== CRITICAL: SPLIT CHRONOLOGICALLY FIRST ======
    print("Creating chronological train/val/test split...")
    n_total = len(merged_data)
    
    # Add gap of forecast_horizon between splits (prevent lookahead bias)
    train_end = int(n_total * train_split)
    train_gap = forecast_horizon  # Gap after train
    val_start = train_end + train_gap
    val_end = val_start + int(n_total * val_split)
    val_gap = forecast_horizon
    test_start = val_end + val_gap
    
    print(f"  Total rows: {n_total}")
    print(f"  Train: [0:{train_end}] ({len(merged_data[:train_end])} rows)")
    print(f"  Gap: {train_gap} rows (forecast_horizon)")
    print(f"  Val: [{val_start}:{val_end}] ({len(merged_data[val_start:val_end])} rows)")
    print(f"  Gap: {val_gap} rows (forecast_horizon)")
    print(f"  Test: [{test_start}:end] ({len(merged_data[test_start:])} rows)")
    
    # Split into train/val/test on raw data
    train_data_raw = merged_data.iloc[:train_end].values
    val_data_raw = merged_data.iloc[val_start:val_end].values
    test_data_raw = merged_data.iloc[test_start:].values
    
    # ====== FIT SCALER ON TRAINING DATA ONLY ======
    print("\nFitting MinMaxScaler on training data only...")
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_data_raw)
    print("  [OK] Scaler fitted on training set")
    
    # Transform all splits using the training-fitted scaler
    train_data_scaled = scaler.transform(train_data_raw)
    val_data_scaled = scaler.transform(val_data_raw)
    test_data_scaled = scaler.transform(test_data_raw)
    
    # Create sequences
    print("\nCreating sequences...")
    X_train, y_train = create_sequences(train_data_scaled, lookback, forecast_horizon, mode=mode,
                                        raw_prices=train_data_raw[:, 0])
    X_val, y_val = create_sequences(val_data_scaled, lookback, forecast_horizon, mode=mode,
                                    raw_prices=val_data_raw[:, 0])
    X_test, y_test = create_sequences(test_data_scaled, lookback, forecast_horizon, mode=mode,
                                      raw_prices=test_data_raw[:, 0])
    
    print(f"  Sequences created:")
    print(f"    X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"    X_val: {X_val.shape}, y_val: {y_val.shape}")
    print(f"    X_test: {X_test.shape}, y_test: {y_test.shape}")
    
    # Get the latest date and carbon price
    latest_date = merged_data.index[-1]
    latest_carbon_price = float(carbon_prices[-1, 0])
    latest_scaled_data = test_data_scaled[-lookback:]  # Use last lookback window from test split
    
    print(f"\nLatest data point:")
    print(f"  Date: {latest_date.strftime('%Y-%m-%d')}")
    print(f"  Price: ${latest_carbon_price:.2f}")
    
    result = {
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test,
        'scaler': scaler,
        'merged_data': merged_data,
        'carbon_prices': carbon_prices,
        'latest_date': latest_date,
        'latest_carbon_price': latest_carbon_price,
        'latest_scaled_data': latest_scaled_data,
        'lookback': lookback,
        'forecast_horizon': forecast_horizon,
        'n_features': train_data_scaled.shape[1],
        'mode': mode,
        'n_train': len(X_train),
        'n_val': len(X_val),
        'n_test': len(X_test),
    }
    
    print("\n" + "="*60)
    print("Data preparation complete!")
    print("="*60 + "\n")
    
    return result


def inverse_transform_predictions(scaled_predictions, scaler, carbon_price_index=0):
    """
    Inverse transform scaled predictions back to original price scale.
    
    Args:
        scaled_predictions (np.ndarray): Scaled predictions 
            Shape: (n_samples, forecast_horizon) or (n_samples, 1) for single values
        scaler (MinMaxScaler): Fitted scaler (must be fit on training data only)
        carbon_price_index (int): Index of carbon price in feature set (usually 0)
    
    Returns:
        np.ndarray: Predictions in original price scale, shape (n_samples, forecast_horizon)
    
    Raises:
        ValueError: If input shape is invalid
    """
    # Validate input shape
    if scaled_predictions.ndim != 2:
        raise ValueError(
            f"scaled_predictions must be 2D array (n_samples, timesteps). "
            f"Got shape {scaled_predictions.shape} with {scaled_predictions.ndim} dimensions"
        )
    
    n_samples, n_timesteps = scaled_predictions.shape
    n_features = scaler.scale_.shape[0]
    
    # Validate that we have correct number of features
    if carbon_price_index >= n_features:
        raise ValueError(
            f"carbon_price_index {carbon_price_index} out of range for {n_features} features"
        )
    
    # Reshape predictions for inverse transformation
    original_predictions = []
    
    for pred_sequence in scaled_predictions:
        # Validate single sequence shape
        if len(pred_sequence) != n_timesteps:
            raise ValueError(
                f"Inconsistent sequence length: expected {n_timesteps}, got {len(pred_sequence)}"
            )
        
        # Create array with shape (n_timesteps, n_features)
        dummy_array = np.zeros((n_timesteps, n_features))
        # Place scaled predictions in the carbon price column
        dummy_array[:, carbon_price_index] = pred_sequence
        
        # Inverse transform
        unscaled = scaler.inverse_transform(dummy_array)
        # Extract carbon prices
        original_predictions.append(unscaled[:, carbon_price_index])
    
    return np.array(original_predictions)


def reconstruct_prices_from_returns(log_returns, last_price):
    """
    Reconstruct prices from predicted log-returns.
    
    The targets built by create_sequences(mode='return') are cumulative log-returns
    measured from the last observed price, i.e. r_t = log(P_t / P_last). So each
    day is reconstructed directly from P_last (no chaining day-to-day).
    
    Args:
        log_returns (np.ndarray): Predicted log returns, shape (n_samples, forecast_horizon)
        last_price (float or np.ndarray): Last observed price per window
            (scalar, or shape (n_samples,))
    
    Returns:
        np.ndarray: Reconstructed prices, shape (n_samples, forecast_horizon)
    """
    log_returns = np.asarray(log_returns, dtype=float)
    last_price = np.asarray(last_price, dtype=float).reshape(-1, 1)
    # P_t = P_last * exp(r_t)
    return last_price * np.exp(log_returns)


if __name__ == "__main__":
    # Test the data preparation pipeline
    data = prepare_data(ticker='KRBN', years=5, lookback=60, forecast_horizon=30)
    print("Data preparation successful!")
    print(f"Latest carbon price: ${data['latest_carbon_price']:.2f}")
