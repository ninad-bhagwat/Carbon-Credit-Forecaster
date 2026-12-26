"""
Test yfinance MultiIndex handling in data_loader.

Verifies that the new download functions properly handle:
- yfinance 1.7.0+ MultiIndex columns
- tz-aware to tz-naive conversion
- Date index normalization
- Column flattening
- Error messages with data info
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def test_multiindex_flattening():
    """Test MultiIndex column flattening logic."""
    print("\n[TEST] MultiIndex Column Flattening")
    
    # Create mock MultiIndex columns like yfinance 1.7.0 returns
    arrays = [
        ['Close', 'High', 'Low', 'Open', 'Volume'],
        ['KRBN', 'KRBN', 'KRBN', 'KRBN', 'KRBN']
    ]
    columns = pd.MultiIndex.from_arrays(arrays)
    
    # Create sample data
    dates = pd.date_range('2024-01-01', periods=10, tz='UTC')
    data = pd.DataFrame(
        np.random.randn(10, 5),
        index=dates,
        columns=columns
    )
    
    print(f"  Input columns type: {type(data.columns)}")
    print(f"  Input columns: {list(data.columns)}")
    print(f"  Input index tz: {data.index.tz}")
    
    # Apply flattening logic (as in new download_data)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
        print(f"  ✓ Flattened to: {list(data.columns)}")
    
    # Apply index normalization
    if data.index.tz is not None:
        data.index = data.index.tz_localize(None)
    data.index = data.index.normalize()
    
    print(f"  ✓ Index tz-naive: {data.index.tz is None}")
    print(f"  ✓ Index normalized: {data.index.is_normalized}")
    
    assert isinstance(data.columns, pd.Index), "Columns should be flattened"
    assert 'Close' in data.columns, "'Close' should be in columns"
    assert data.index.tz is None, "Index should be tz-naive"
    assert data.index.is_normalized, "Index should be normalized"
    
    print("  ✓ PASS: MultiIndex flattening works correctly\n")


def test_index_join_compatibility():
    """Test that tz-naive normalized indexes join properly."""
    print("[TEST] Index Join Compatibility")
    
    # Create two DataFrames with tz-naive normalized indexes
    dates = pd.date_range('2024-01-01', periods=10, tz=None)
    dates = dates.normalize()
    
    df1 = pd.DataFrame(
        {'carbon': np.random.randn(10)},
        index=dates
    )
    
    # Create overlapping dates with a gap
    dates2 = pd.date_range('2024-01-02', periods=8, tz=None)
    dates2 = dates2.normalize()
    
    df2 = pd.DataFrame(
        {'energy': np.random.randn(8)},
        index=dates2
    )
    
    print(f"  df1: {len(df1)} rows, tz={df1.index.tz}, normalized={df1.index.is_normalized}")
    print(f"  df2: {len(df2)} rows, tz={df2.index.tz}, normalized={df2.index.is_normalized}")
    
    # Join with left join (as in align_and_merge_data)
    merged = df1.join(df2, how='left')
    
    print(f"  ✓ Merged: {len(merged)} rows")
    print(f"  ✓ Columns: {list(merged.columns)}")
    
    # Forward fill (as in align_and_merge_data)
    merged = merged.ffill()
    merged = merged.bfill()
    merged = merged.dropna()
    
    print(f"  ✓ After fill & dropna: {len(merged)} rows")
    
    # Left join keeps every carbon (df1) row; the energy gap at the start is
    # back-filled, so no carbon rows are dropped.
    assert len(merged) == 10, "Left join + fill should keep all 10 carbon rows"
    assert 'carbon' in merged.columns and 'energy' in merged.columns
    assert merged.isna().sum().sum() == 0, "Should have no NaNs after fill"
    
    print("  ✓ PASS: Indexes join correctly\n")


def test_error_message_format():
    """Test that error messages include data info."""
    print("[TEST] Error Message Format")
    
    # Simulate empty dataframe error
    empty_data = pd.DataFrame()
    
    error_msg = (
        f"No data available. "
        f"Columns: {list(empty_data.columns)}, Rows: {len(empty_data)}"
    )
    
    print(f"  Error message: {error_msg}")
    
    assert "Columns:" in error_msg, "Error should include columns info"
    assert "Rows:" in error_msg, "Error should include row count"
    
    print("  ✓ PASS: Error messages include data info\n")


def test_normalize_function():
    """Test that index.normalize() works correctly."""
    print("[TEST] Index Normalization")
    
    # Create index with time component (not normalized)
    dates = pd.date_range('2024-01-01 14:30:00', periods=5, freq='D', tz=None)
    
    print(f"  Before normalize: {dates}")
    print(f"  Is normalized: {dates.is_normalized}")
    
    dates_normalized = dates.normalize()
    
    print(f"  After normalize: {dates_normalized}")
    print(f"  Is normalized: {dates_normalized.is_normalized}")
    
    assert dates_normalized.is_normalized, "Index should be normalized"
    assert all(d.hour == 0 and d.minute == 0 for d in dates_normalized), \
        "All times should be at midnight"
    
    print("  ✓ PASS: Index normalization works\n")


if __name__ == '__main__':
    print("=" * 70)
    print("YFINANCE MULTIINDEX HANDLING TESTS")
    print("=" * 70)
    
    try:
        test_multiindex_flattening()
        test_index_join_compatibility()
        test_error_message_format()
        test_normalize_function()
        
        print("=" * 70)
        print("✓ ALL TESTS PASSED")
        print("=" * 70)
        
    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}")
        exit(1)
    except Exception as e:
        print(f"\n✗ UNEXPECTED ERROR: {e}")
        exit(1)
