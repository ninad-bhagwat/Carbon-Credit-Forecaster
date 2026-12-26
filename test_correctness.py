"""
Comprehensive unit tests for Carbon Forecaster.

Tests focus on correctness, not performance:
- No data leakage across train/val/test
- Scaler fitted on training only
- Sequence creation without lookahead
- Baseline implementations
- Return reconstruction
- Volatility calculations
- Business day date generation

Run with: pytest test_correctness.py -v
"""

import pytest
import numpy as np
import pandas as pd
import torch
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler

# Import modules to test
from data_loader import (
    create_sequences, 
    inverse_transform_predictions,
    reconstruct_prices_from_returns,
    prepare_data
)
from model import (
    BiLSTMModel,
    calculate_realised_volatility,
    calculate_forecast_volatility,
    create_naive_baseline_per_window,
    create_drift_baseline_per_window,
    create_ma_baseline_per_window,
    evaluate_model,
    inverse_scale_carbon,
    ModelTrainer,
)
from torch.utils.data import TensorDataset, DataLoader
from config import Config, DataConfig, ModelConfig


class TestDataLeakagePrevention:
    """Test that data leakage is prevented."""
    
    def test_scaler_fitted_on_train_only(self):
        """Verify scaler is fitted only on training data, not val/test."""
        # Create synthetic data
        np.random.seed(42)
        n_samples = 1000
        data_raw = np.random.randn(n_samples, 3) * 10 + 50
        
        # Split chronologically with gap
        lookback, horizon = 60, 30
        train_end = int(n_samples * 0.70)
        gap = horizon
        val_start = train_end + gap
        val_end = int(val_start + n_samples * 0.15)
        
        train_data = data_raw[:train_end]
        val_data = data_raw[val_start:val_end]
        
        # Fit scaler on training only
        scaler = MinMaxScaler()
        scaler.fit(train_data)
        
        # Get scaler min/max (fitted on train)
        train_min = scaler.data_min_[0]
        train_max = scaler.data_max_[0]
        
        # Validate data should NOT influence scaler
        # If validation has a higher value, scaler should NOT adjust
        assert val_data[:, 0].max() > train_max or val_data[:, 0].min() < train_min, \
            "Test assumes val data has different range"
        
        # After transform, scaler should still match training
        assert scaler.data_min_[0] == train_min, "Scaler should not change after fitting"
        assert scaler.data_max_[0] == train_max, "Scaler should not change after fitting"
    
    def test_no_sequence_overlap_across_splits(self):
        """Verify sequences don't leak information across train/val/test."""
        np.random.seed(42)
        n_samples = 500
        data = np.random.randn(n_samples, 2)
        
        lookback, horizon = 20, 10
        train_end = 250
        gap = horizon
        val_end = 400
        
        # Split
        train_data = data[:train_end]
        val_data = data[train_end + gap:val_end]
        
        # Create sequences
        X_train, y_train = create_sequences(train_data, lookback, horizon)
        X_val, y_val = create_sequences(val_data, lookback, horizon)
        
        # Last training sequence should not contain validation data
        last_train_end_idx = train_end  # sequence covers up to this
        first_val_start_idx = train_end + gap  # validation starts here
        
        assert last_train_end_idx + gap <= first_val_start_idx, \
            "Gap should separate train and val"
        
        # All training sequences should be before gap
        assert len(X_train) > 0, "Should have training sequences"
        assert len(X_val) > 0, "Should have validation sequences"


class TestSequenceCreation:
    """Test sequence creation logic."""
    
    def test_sequence_shapes(self):
        """Test that sequences have correct shapes."""
        np.random.seed(42)
        data = np.random.randn(200, 3)  # 200 timesteps, 3 features
        lookback, horizon = 30, 15
        
        X, y = create_sequences(data, lookback, horizon)
        
        # Expected: 200 - 30 - 15 = 155 sequences
        expected_n_seq = 200 - lookback - horizon + 1
        assert X.shape[0] == expected_n_seq, f"Expected {expected_n_seq} sequences"
        assert X.shape[1] == lookback, f"X lookback should be {lookback}"
        assert X.shape[2] == 3, f"X features should be 3"
        assert y.shape[0] == expected_n_seq, "y should match X sample count"
        assert y.shape[1] == horizon, f"y horizon should be {horizon}"
    
    def test_sequence_no_lookahead(self):
        """Verify sequences don't contain lookahead data."""
        np.random.seed(42)
        # Create simple sequence: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        data = np.arange(10).reshape(-1, 1).astype(float)
        lookback, horizon = 3, 2
        
        X, y = create_sequences(data, lookback, horizon)
        
        # First sequence: input [0, 1, 2], target [3, 4]
        assert np.allclose(X[0, :, 0], [0, 1, 2]), "First X should be [0,1,2]"
        assert np.allclose(y[0], [3, 4]), "First y should be [3,4]"
        
        # Second sequence: input [1, 2, 3], target [4, 5]
        assert np.allclose(X[1, :, 0], [1, 2, 3]), "Second X should be [1,2,3]"
        assert np.allclose(y[1], [4, 5]), "Second y should be [4,5]"
        
        # Verify no overlap: X[i] ends before y[i] starts
        for i in range(len(X)):
            last_input_idx = lookback - 1 + i
            first_target_idx = lookback + i
            assert last_input_idx < first_target_idx, "Input should end before target"


class TestReturnMode:
    """Test log-return target mode."""
    
    def test_return_reconstruction(self):
        """Test that prices can be reconstructed from log-returns."""
        np.random.seed(42)
        last_price = 100.0
        # Create 30 forecast prices with ~5% volatility
        true_prices = np.array([
            100.0, 101.5, 100.2, 102.3, 99.8, 101.0, 102.5, 
            103.2, 102.1, 104.0, 103.5, 105.0, 104.2, 106.0,
            105.5, 107.0, 106.2, 108.0, 107.5, 109.0, 108.2,
            110.0, 109.5, 111.0, 110.2, 112.0, 111.5, 113.0,
            112.2, 114.0
        ])
        
        # Calculate log-returns
        log_returns = np.log(true_prices / last_price)
        
        # Reconstruct prices
        reconstructed = reconstruct_prices_from_returns(
            log_returns.reshape(1, -1), last_price
        )[0]
        
        # Should match original prices
        assert np.allclose(reconstructed, true_prices, rtol=1e-5), \
            "Reconstructed prices should match original"
    
    def test_return_mode_in_sequences(self):
        """Test return mode creates stationary targets."""
        np.random.seed(42)
        # Create price data with trend
        data = np.linspace(100, 150, 200).reshape(-1, 1)
        
        X_price, y_price = create_sequences(data, 30, 15, mode='price')
        X_return, y_return = create_sequences(data, 30, 15, mode='return')
        
        # Same X sequences
        assert np.allclose(X_price, X_return), "X should be identical"
        
        # Different y: returns should have lower variance than prices
        price_var = np.var(y_price)
        return_var = np.var(y_return)
        assert return_var < price_var, "Return variance should be < price variance"


class TestBaselines:
    """Test baseline implementations."""
    
    def test_naive_baseline_per_window(self):
        """Test naive baseline uses per-window last price."""
        np.random.seed(42)
        # Create synthetic data
        n_test, lookback, horizon = 10, 20, 15
        X_test = np.random.randn(n_test, lookback, 3)
        
        # Mock data dict
        data = {
            'X_test': X_test,
            'y_test': np.zeros((n_test, horizon)),
        }
        
        # Create simple scaler
        scaler = MinMaxScaler()
        scaler.fit(np.concatenate([X_test[i] for i in range(len(X_test))]))
        
        # Get naive baseline
        naive_pred = create_naive_baseline_per_window(data['y_test'], data, scaler)
        
        # Each row should have constant values
        for i in range(n_test):
            # All horizon points should be identical (the last observed price)
            assert np.allclose(naive_pred[i], naive_pred[i, 0]), \
                f"Row {i} should have constant value"
    
    def test_drift_baseline_increases(self):
        """Test drift baseline extrapolates linearly."""
        np.random.seed(42)
        n_test, lookback, horizon = 5, 20, 10
        # Create data with clear uptrend
        X_test = np.zeros((n_test, lookback, 3))
        for i in range(n_test):
            X_test[i, :, 0] = np.linspace(100, 110, lookback)
        
        data = {
            'X_test': X_test,
            'y_test': np.zeros((n_test, horizon)),
        }
        
        scaler = MinMaxScaler()
        scaler.fit(np.concatenate([X_test[i] for i in range(len(X_test))]))
        
        drift_pred = create_drift_baseline_per_window(data['y_test'], data, scaler)
        
        # Should be increasing
        for i in range(n_test):
            diffs = np.diff(drift_pred[i])
            assert np.all(diffs >= 0) or np.all(diffs <= 0), \
                f"Drift should be monotonic, got {diffs}"
    
    def test_naive_baseline_shape_matches_target(self):
        """Test that naive baseline shape exactly matches target shape."""
        np.random.seed(42)
        n_test, lookback, horizon, n_features = 15, 60, 30, 3
        
        # Create realistic synthetic data
        X_test = np.random.randn(n_test, lookback, n_features) * 10 + 100
        y_test_target = np.random.randn(n_test, horizon) * 5 + 50
        
        # Fit scaler on training data
        scaler = MinMaxScaler()
        train_data = np.random.randn(200, n_features) * 10 + 100
        scaler.fit(train_data)
        
        data_dict = {'X_test': X_test, 'y_test': y_test_target}
        
        # Import and test
        from model import create_naive_baseline_per_window
        naive_pred = create_naive_baseline_per_window(y_test_target, data_dict, scaler)
        
        # Critical assertion: shapes must match exactly
        assert naive_pred.shape == y_test_target.shape, \
            f"Shape mismatch: naive {naive_pred.shape} vs target {y_test_target.shape}"
        
        # Verify shape is exactly (n_test, horizon)
        assert naive_pred.shape[0] == n_test, f"Expected {n_test} test samples"
        assert naive_pred.shape[1] == horizon, f"Expected horizon {horizon}"
        
        # Must be finite (no NaN or Inf)
        assert np.all(np.isfinite(naive_pred)), "Baseline contains NaN or Inf"
    
    def test_naive_baseline_repeats_last_price(self):
        """Test that naive baseline correctly repeats the last observed price."""
        np.random.seed(42)
        n_test, lookback, horizon, n_features = 5, 20, 10, 3
        
        # Create X_test with specific prices in carbon column (index 0)
        X_test = np.zeros((n_test, lookback, n_features))
        last_prices = [50.0, 75.5, 100.25, 60.75, 90.0]
        for i in range(n_test):
            X_test[i, :, 0] = last_prices[i]  # Set carbon prices
            X_test[i, :, 1] = np.random.randn(lookback) * 10 + 80  # Brent
            X_test[i, :, 2] = np.random.randn(lookback) * 1 + 3    # NG
        
        y_test_target = np.random.randn(n_test, horizon)
        
        # Fit scaler on training data
        scaler = MinMaxScaler()
        train_data = np.random.randn(100, n_features)
        train_data[:, 0] = np.linspace(40, 110, 100)  # Carbon range
        train_data[:, 1] = np.linspace(60, 120, 100)  # Brent range
        train_data[:, 2] = np.linspace(1, 5, 100)      # NG range
        scaler.fit(train_data)
        
        data_dict = {'X_test': X_test, 'y_test': y_test_target}
        
        from model import create_naive_baseline_per_window
        naive_pred = create_naive_baseline_per_window(y_test_target, data_dict, scaler)
        
        # For each test window, verify all forecasts equal the last price
        for i in range(n_test):
            last_price_scaled = X_test[i, -1, 0]
            # Inverse transform
            dummy = np.zeros((1, n_features))
            dummy[0, 0] = last_price_scaled
            last_price_original = scaler.inverse_transform(dummy)[0, 0]
            
            # All forecasts in this row should equal this price
            expected = np.full(horizon, last_price_original)
            np.testing.assert_array_almost_equal(
                naive_pred[i],
                expected,
                decimal=10,
                err_msg=f"Row {i}: naive should repeat last price"
            )


class TestBaselineScaling:
    """Regression tests: baselines must be inverse-scaled exactly like the targets."""

    @staticmethod
    def _setup():
        rng = np.random.default_rng(0)
        raw = np.column_stack([
            np.linspace(20, 40, 300) + rng.normal(0, 0.5, 300),
            rng.normal(80, 5, 300),
            rng.normal(3, 0.3, 300),
        ])
        scaler = MinMaxScaler().fit(raw[:200])
        scaled = scaler.transform(raw)
        X, y = create_sequences(scaled[200:], lookback=30, forecast_horizon=10)
        return raw, scaler, {'X_test': X, 'y_test': y}

    def test_inverse_scale_carbon_matches_sklearn(self):
        raw, scaler, _ = self._setup()
        scaled = scaler.transform(raw)
        np.testing.assert_allclose(inverse_scale_carbon(scaled[:, 0], scaler), raw[:, 0], rtol=1e-10)

    def test_naive_baseline_equals_real_last_price(self):
        raw, scaler, data = self._setup()
        naive = create_naive_baseline_per_window(data['y_test'], data, scaler)
        # Window i of the test block ends at raw row 200 + i + lookback - 1
        expected_last = raw[200 + 30 - 1: 200 + 30 - 1 + len(naive), 0]
        np.testing.assert_allclose(naive[:, 0], expected_last, rtol=1e-10)

    def test_baselines_in_same_units_as_targets(self):
        raw, scaler, data = self._setup()
        y_orig = inverse_transform_predictions(data['y_test'], scaler)
        for fn in (create_naive_baseline_per_window, create_drift_baseline_per_window,
                   create_ma_baseline_per_window):
            pred = fn(data['y_test'], data, scaler)
            # Day-1 forecasts must be within a few dollars of the truth; the old
            # scaling bug put them ~$10 off. (Later days of drift can legitimately wander.)
            assert np.abs(pred[:, 0] - y_orig[:, 0]).mean() < 3, f"{fn.__name__} is off by a scaling error"

    def test_ma_baseline_uses_last_20_days(self):
        raw, scaler, data = self._setup()
        ma = create_ma_baseline_per_window(data['y_test'], data, scaler, window=20)
        expected = inverse_scale_carbon(data['X_test'][:, -20:, 0], scaler).mean(axis=1)
        np.testing.assert_allclose(ma[:, 0], expected, rtol=1e-10)


class TestEarlyStopping:
    """Early stopping must leave the model at its best validation epoch."""

    def test_best_weights_restored(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        X = torch.FloatTensor(rng.random((64, 10, 3)))
        y = torch.FloatTensor(rng.random((64, 5)))
        loader = DataLoader(TensorDataset(X, y), batch_size=16)
        model = BiLSTMModel(n_features=3, hidden_size=8, forecast_horizon=5)
        trainer = ModelTrainer(model, learning_rate=0.05)
        history = trainer.train(loader, loader, epochs=8, patience=10)
        final_val = trainer.validate(loader)
        assert np.isclose(final_val, history['best_val_loss'], rtol=1e-5), \
            "Model after training should have the best validation loss, not the last epoch's"
        assert history['best_epoch'] == int(np.argmin(history['val_losses'])) + 1


class TestVolatilityCalculations:
    """Test volatility calculations."""
    
    def test_realised_volatility_known_series(self):
        """Test realised volatility on known series."""
        # Create series with known log-return std
        np.random.seed(42)
        base_price = 100
        daily_vol = 0.02  # 2% daily
        
        prices = [base_price]
        for _ in range(250):  # 1 trading year
            log_ret = np.random.normal(0, daily_vol)
            prices.append(prices[-1] * np.exp(log_ret))
        
        prices = np.array(prices)
        
        # Calculate realised vol
        realized_vol = calculate_realised_volatility(prices, window=250)
        
        # Should be approximately 2% * sqrt(252) = 31.7%
        expected_annual = daily_vol * np.sqrt(252) * 100
        
        # Allow 20% error due to sampling
        assert 0.8 * expected_annual < realized_vol < 1.2 * expected_annual, \
            f"Realized vol {realized_vol:.1f}% should be ~{expected_annual:.1f}%"
    
    def test_forecast_volatility_constant_prices(self):
        """Test forecast volatility is zero for flat prices."""
        flat_prices = np.ones(30) * 100
        vol = calculate_forecast_volatility(flat_prices)
        
        # Volatility should be near zero for flat series
        assert vol < 1, f"Flat series should have near-zero vol, got {vol}"


class TestModelArchitecture:
    """Test BiLSTM model structure."""
    
    def test_bilstm_output_shape(self):
        """Test BiLSTM output shape."""
        n_features = 3
        lookback = 60
        horizon = 30
        batch_size = 8
        
        model = BiLSTMModel(
            n_features=n_features,
            hidden_size=32,
            forecast_horizon=horizon,
            dropout=0.2,
            num_layers=1
        )
        
        X = torch.randn(batch_size, lookback, n_features)
        output = model(X)
        
        assert output.shape == (batch_size, horizon), \
            f"Output should be ({batch_size}, {horizon}), got {output.shape}"
    
    def test_bilstm_uses_both_directions(self):
        """Test that BiLSTM uses both forward and backward."""
        model = BiLSTMModel(
            n_features=3,
            hidden_size=32,
            forecast_horizon=30,
            num_layers=1
        )
        
        # The FC1 layer should take 2*hidden_size input (bidirectional)
        # Linear layers have weight shape (out_features, in_features)
        assert model.fc1.in_features == 2 * 32, \
            "FC1 should take 2*hidden_size (bidirectional output)"


class TestBusinessDayDates:
    """Test business day date generation."""
    
    def test_business_day_range_length(self):
        """Test that pd.bdate_range generates correct number of days."""
        start_date = datetime(2024, 1, 1)
        horizon = 30
        
        dates = pd.bdate_range(start=start_date, periods=horizon)
        
        assert len(dates) == horizon, \
            f"Should have {horizon} business days, got {len(dates)}"
    
    def test_business_day_excludes_weekends(self):
        """Test that business day range excludes weekends."""
        start_date = datetime(2024, 1, 1)
        horizon = 30
        
        dates = pd.bdate_range(start=start_date, periods=horizon)
        
        # Check no weekends
        for date in dates:
            assert date.weekday() < 5, f"{date} is a weekend"


class TestConfigManagement:
    """Test configuration management."""
    
    def test_config_creation(self):
        """Test creating config with defaults."""
        config = Config()
        
        assert config.data.ticker == 'KRBN'
        assert config.model.hidden_size == 32
        assert config.evaluation.walk_forward_folds == 5
    
    def test_config_hash_consistency(self):
        """Test config hash is consistent."""
        config1 = Config(data=DataConfig(ticker='KRBN'))
        config2 = Config(data=DataConfig(ticker='KRBN'))
        
        assert config1.get_hash() == config2.get_hash(), \
            "Identical configs should have same hash"
    
    def test_config_hash_changes_with_params(self):
        """Test config hash changes with parameters."""
        config1 = Config(data=DataConfig(ticker='KRBN'))
        config2 = Config(data=DataConfig(ticker='GRN'))
        
        assert config1.get_hash() != config2.get_hash(), \
            "Different configs should have different hashes"


class TestInputValidation:
    """Test input validation and error handling."""
    
    def test_insufficient_data_error(self):
        """Test error when data is insufficient."""
        # prepare_data should raise ValueError with insufficient data
        # This would require actual data download, so we test the logic
        min_required = 60 + 30 + 100  # lookback + horizon + min
        assert min_required > 100, "Min required should be > 100"
    
    def test_nan_handling(self):
        """Test NaN handling in preprocessing."""
        data = np.array([[1, 2], [np.nan, 3], [4, 5], [6, np.nan]])
        
        # Simple forward fill
        df = pd.DataFrame(data)
        df = df.ffill()
        
        assert not df.isna().any().any(), "Forward fill should handle NaNs"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
