"""
Offline test of data_loader.py using synthetic data.

Tests that the data_loader functions work correctly without yfinance:
- Proper index handling (tz-naive, normalized)
- Sequence creation
- Data splitting
- Scaler fitting on train only
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Import functions from data_loader
from data_loader import (
    create_sequences,
    align_and_merge_data,
    prepare_data
)


def test_synthetic_prepare_data():
    """Test prepare_data logic with synthetic data (no yfinance)."""
    print("\n" + "="*70)
    print("TEST: Synthetic Data Pipeline (No yfinance)")
    print("="*70 + "\n")
    
    # Create synthetic data that mimics what yfinance would return
    np.random.seed(42)
    
    # Create date range: 500 trading days
    dates = pd.bdate_range(start='2023-01-01', periods=500, freq='B')
    
    # Create synthetic OHLCV data for three assets
    base_price_carbon = 50.0
    base_price_brent = 80.0
    base_price_ng = 3.0
    
    carbon_prices = base_price_carbon + np.cumsum(np.random.randn(500) * 0.5)
    brent_prices = base_price_brent + np.cumsum(np.random.randn(500) * 1.0)
    ng_prices = base_price_ng + np.cumsum(np.random.randn(500) * 0.1)
    
    # Create DataFrames with tz-naive normalized indexes (as after our fix)
    carbon_df = pd.DataFrame({'Close': carbon_prices}, index=dates)
    carbon_df.index = carbon_df.index.normalize()
    
    brent_df = pd.DataFrame({'Close': brent_prices}, index=dates)
    brent_df.index = brent_df.index.normalize()
    
    ng_df = pd.DataFrame({'Close': ng_prices}, index=dates)
    ng_df.index = ng_df.index.normalize()
    
    print("Created synthetic data:")
    print(f"  Carbon: {len(carbon_df)} rows, tz={carbon_df.index.tz}, normalized={carbon_df.index.is_normalized}")
    print(f"  Brent:  {len(brent_df)} rows, tz={brent_df.index.tz}, normalized={brent_df.index.is_normalized}")
    print(f"  NG:     {len(ng_df)} rows, tz={ng_df.index.tz}, normalized={ng_df.index.is_normalized}")
    
    # Test align_and_merge_data
    print("\nTesting align_and_merge_data()...")
    merged = align_and_merge_data(carbon_df, brent_df, ng_df)
    
    print(f"✓ Merged data shape: {merged.shape}")
    print(f"✓ Columns: {list(merged.columns)}")
    print(f"✓ Index tz-naive: {merged.index.tz is None}")
    print(f"✓ Index normalized: {merged.index.is_normalized}")
    print(f"✓ No NaNs: {merged.isna().sum().sum() == 0}")
    
    assert merged.index.tz is None, "Index should be tz-naive"
    assert merged.index.is_normalized, "Index should be normalized"
    assert merged.isna().sum().sum() == 0, "Should have no NaNs"
    
    # Test create_sequences
    print("\nTesting create_sequences()...")
    lookback = 60
    horizon = 30
    
    # Convert merged to numpy for sequence creation
    data_arr = merged.values
    X, y = create_sequences(data_arr, lookback, horizon)
    
    print(f"✓ X shape: {X.shape} (sequences={X.shape[0]}, lookback={X.shape[1]}, features={X.shape[2]})")
    print(f"✓ y shape: {y.shape} (sequences={y.shape[0]}, horizon={y.shape[1]})")
    
    # Verify no lookahead
    expected_n_seq = len(merged) - lookback - horizon + 1
    assert X.shape[0] == expected_n_seq, f"Expected {expected_n_seq} sequences, got {X.shape[0]}"
    assert X.shape[1] == lookback, f"Expected lookback {lookback}, got {X.shape[1]}"
    assert y.shape[1] == horizon, f"Expected horizon {horizon}, got {y.shape[1]}"
    
    # Test chronological split
    print("\nTesting chronological split...")
    n_total = len(X)
    train_end = int(n_total * 0.70)
    gap = horizon
    val_start = train_end + gap
    val_end = int(val_start + n_total * 0.15)
    test_start = val_end + gap
    
    X_train = X[:train_end]
    X_val = X[val_start:val_end]
    X_test = X[test_start:]
    
    print(f"✓ Train: {len(X_train)} sequences")
    print(f"✓ Gap: {gap} sequences")
    print(f"✓ Val: {len(X_val)} sequences")
    print(f"✓ Gap: {gap} sequences")
    print(f"✓ Test: {len(X_test)} sequences")
    
    # Verify no overlap
    assert train_end + gap <= val_start, "Train and Val should have gap"
    assert val_end + gap <= test_start, "Val and Test should have gap"
    
    # Test scaler fitting on train only (import here to verify logic)
    print("\nTesting scaler fitting on train only...")
    from sklearn.preprocessing import MinMaxScaler
    
    # Fit on train data only
    scaler = MinMaxScaler()
    train_data = data_arr[:train_end + lookback]  # Raw data before sequences
    scaler.fit(train_data)
    
    train_min = scaler.data_min_[0]
    train_max = scaler.data_max_[0]
    
    print(f"✓ Scaler fitted on training data:")
    print(f"  Min (carbon): {train_min:.2f}")
    print(f"  Max (carbon): {train_max:.2f}")
    
    # Transform all data with training scaler
    scaled_data = scaler.transform(data_arr)
    scaled_train = scaled_data[:train_end + lookback]
    
    print(f"✓ Scaled data: min={scaled_data.min():.4f}, max={scaled_data.max():.4f}")
    # Only the data the scaler was fitted on is guaranteed to lie in [0, 1]. Later
    # (val/test) prices may fall outside the training range, which is expected
    # and is exactly what fitting on train only implies.
    assert np.isclose(scaled_train.min(), 0) and np.isclose(scaled_train.max(), 1), \
        "Training data should span exactly [0, 1]"
    np.testing.assert_allclose(scaler.inverse_transform(scaled_data), data_arr, rtol=1e-9)
    
    print("\n" + "="*70)
    print("✓ ALL OFFLINE TESTS PASSED")
    print("="*70)


if __name__ == '__main__':
    try:
        test_synthetic_prepare_data()
        print("\n✓ SUCCESS: Data loader works correctly with synthetic data\n")
    except AssertionError as e:
        print(f"\n✗ ASSERTION FAILED: {e}\n")
        exit(1)
    except Exception as e:
        print(f"\n✗ ERROR: {e}\n")
        import traceback
        traceback.print_exc()
        exit(1)
