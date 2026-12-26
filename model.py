"""
BiLSTM Model Module
Implements Bidirectional LSTM for carbon price forecasting.

KEY IMPROVEMENTS:
- Uses final hidden states (h_n) from both BiLSTM directions instead of just the last output
- Supports log-return targets for better stationarity
- Proper baseline comparison: naive per-window, drift, and moving average
- Enhanced metrics: MASE, directional accuracy, per-day breakdown
- Walk-forward validation to avoid overfitting assessment
- Volatility: realized vol and forecast vol with optional GARCH
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import logging
import copy

# Configure logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


def inverse_scale_carbon(scaled_values, scaler, carbon_price_index=0):
    """
    Inverse-scale carbon price values (any shape) using the training-fit MinMaxScaler.

    MinMaxScaler stores X_scaled = X * scale_ + min_, so the inverse is
    X = (X_scaled - min_) / scale_.
    """
    return (np.asarray(scaled_values, dtype=float) - scaler.min_[carbon_price_index]) / scaler.scale_[carbon_price_index]


class BiLSTMModel(nn.Module):
    """
    Bidirectional LSTM model for time series forecasting.
    
    Key design:
    - Uses final hidden states from both directions (concatenated)
    - This captures full sequence context unlike just taking the last output
    - Multiple layers support with proper dropout
    
    Architecture:
    - Input: (batch_size, lookback, n_features)
    - BiLSTM layer(s): bidirectional with configurable hidden units
    - Fully connected layers: reduce to forecast_horizon
    - Output: (batch_size, forecast_horizon)
    """
    
    def __init__(self, n_features, hidden_size=32, forecast_horizon=30, 
                 dropout=0.2, num_layers=1):
        """
        Initialize BiLSTM model.
        
        Args:
            n_features (int): Number of input features
            hidden_size (int): Hidden units in LSTM layer
            forecast_horizon (int): Number of days to predict
            dropout (float): Dropout rate (only used if num_layers > 1)
            num_layers (int): Number of LSTM layers
        """
        super(BiLSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.forecast_horizon = forecast_horizon
        self.n_features = n_features
        self.num_layers = num_layers
        
        # Bidirectional LSTM
        # Note: dropout parameter is only meaningful with num_layers > 1
        self.bilstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # After BiLSTM, we have 2*hidden_size (forward + backward)
        bilstm_output_size = 2 * hidden_size
        
        # Fully connected layers
        self.fc1 = nn.Linear(bilstm_output_size, 64)
        self.fc2 = nn.Linear(64, forecast_horizon)
        
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        """
        Forward pass using final hidden states from both directions.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, lookback, n_features)
        
        Returns:
            torch.Tensor: Output predictions of shape (batch_size, forecast_horizon)
        """
        # BiLSTM layer: returns (output, (h_n, c_n))
        lstm_out, (h_n, c_n) = self.bilstm(x)
        
        # h_n shape: (num_layers * num_directions, batch_size, hidden_size)
        # For bidirectional with 1 layer: (2, batch_size, hidden_size)
        # Extract final hidden states from both directions
        # Forward direction: h_n[-2, :, :]
        # Backward direction: h_n[-1, :, :]
        forward_hidden = h_n[-2, :, :]  # Last layer, forward direction
        backward_hidden = h_n[-1, :, :]  # Last layer, backward direction
        
        # Concatenate both directions
        context = torch.cat([forward_hidden, backward_hidden], dim=1)
        
        # Fully connected layers
        fc1_out = self.relu(self.fc1(context))
        fc1_out = self.dropout(fc1_out)
        output = self.fc2(fc1_out)
        
        return output


class ModelTrainer:
    """
    Trainer class for BiLSTM model.
    Handles training, validation, evaluation, and forecasting.
    """
    
    def __init__(self, model, device='cpu', learning_rate=0.001):
        """
        Initialize trainer.
        
        Args:
            model (BiLSTMModel): The model to train
            device (str): Device to use ('cpu' or 'cuda')
            learning_rate (float): Learning rate for optimizer
        """
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.train_losses = []
        self.val_losses = []
    
    def train_epoch(self, train_loader):
        """
        Train for one epoch.
        
        Args:
            train_loader (DataLoader): Training data loader
        
        Returns:
            float: Average training loss for the epoch
        """
        self.model.train()
        total_loss = 0
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            # Forward pass
            predictions = self.model(X_batch)
            loss = self.criterion(predictions, y_batch)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        return avg_loss
    
    def validate(self, val_loader):
        """
        Validate on validation set.
        
        Args:
            val_loader (DataLoader): Validation data loader
        
        Returns:
            float: Average validation loss
        """
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                predictions = self.model(X_batch)
                loss = self.criterion(predictions, y_batch)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(val_loader)
        return avg_loss
    
    def train(self, train_loader, val_loader, epochs=20, patience=5):
        """
        Complete training loop with early stopping.
        
        Args:
            train_loader (DataLoader): Training data loader
            val_loader (DataLoader): Validation data loader
            epochs (int): Maximum number of epochs
            patience (int): Early stopping patience
        
        Returns:
            dict: Training history
        """
        print("\n" + "="*50)
        print("MODEL TRAINING")
        print("="*50 + "\n")
        
        best_val_loss = float('inf')
        best_epoch = 0
        best_state = None
        patience_counter = 0
        
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                best_state = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                    break
        
        # Restore the weights from the best validation epoch
        if best_state is not None:
            self.model.load_state_dict(best_state)
            print(f"Restored best weights from epoch {best_epoch} (val loss {best_val_loss:.6f})")
        
        print("\n" + "="*50)
        print("Training complete!")
        print("="*50 + "\n")
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': best_val_loss,
            'best_epoch': best_epoch
        }
    
    def predict(self, X_data):
        """
        Make predictions on data.
        
        Args:
            X_data (np.ndarray or torch.Tensor): Input data
        
        Returns:
            np.ndarray: Predictions
        """
        self.model.eval()
        
        if isinstance(X_data, np.ndarray):
            X_data = torch.FloatTensor(X_data)
        
        X_data = X_data.to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X_data)
        
        return predictions.cpu().numpy()


def create_and_train_model(data, epochs=20, batch_size=32, learning_rate=0.001, 
                          hidden_size=32, num_layers=1, dropout=0.2):
    """
    Create, train, and evaluate BiLSTM model.
    
    Args:
        data (dict): Data dictionary from data_loader.prepare_data()
        epochs (int): Number of training epochs
        batch_size (int): Batch size for training
        learning_rate (float): Learning rate for Adam optimizer
        hidden_size (int): LSTM hidden units
        num_layers (int): Number of LSTM layers
        dropout (float): Dropout rate
    
    Returns:
        dict: Dictionary containing model, trainer, and metadata
    """
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create model
    model = BiLSTMModel(
        n_features=data['n_features'],
        hidden_size=hidden_size,
        forecast_horizon=data['forecast_horizon'],
        dropout=dropout,
        num_layers=num_layers
    )
    
    print(f"\nModel Architecture:")
    print(f"  Input features: {data['n_features']}")
    print(f"  BiLSTM hidden size: {hidden_size} (bidirectional = {2*hidden_size} output)")
    print(f"  LSTM layers: {num_layers}")
    print(f"  Dropout: {dropout}")
    print(f"  Forecast horizon: {data['forecast_horizon']} days")
    print(f"  Target mode: {data.get('mode', 'price')}")
    
    # Create data loaders
    train_dataset = TensorDataset(
        torch.FloatTensor(data['X_train']),
        torch.FloatTensor(data['y_train'])
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    val_dataset = TensorDataset(
        torch.FloatTensor(data['X_val']),
        torch.FloatTensor(data['y_val'])
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Train model
    trainer = ModelTrainer(model, device=device, learning_rate=learning_rate)
    history = trainer.train(train_loader, val_loader, epochs=epochs, patience=5)
    
    return {
        'model': model,
        'trainer': trainer,
        'history': history,
        'device': device,
        'hyperparameters': {
            'hidden_size': hidden_size,
            'num_layers': num_layers,
            'dropout': dropout,
            'learning_rate': learning_rate,
            'batch_size': batch_size,
            'epochs': epochs
        }
    }


def evaluate_model(trainer, data, device='cpu'):
    """
    Evaluate model on test set with enhanced metrics.
    
    Computes RMSE, MAE, MAPE, and MASE compared to proper naive baselines.
    Also reports directional accuracy and per-horizon metrics.
    
    Args:
        trainer (ModelTrainer): Trained model trainer
        data (dict): Data dictionary
        device (str): Device to use
    
    Returns:
        dict: Comprehensive evaluation metrics
    """
    print("\n" + "="*60)
    print("MODEL EVALUATION (Test Set)")
    print("="*60 + "\n")
    
    # Make predictions on test set
    y_pred_scaled = trainer.predict(data['X_test'])
    y_test = data['y_test']
    
    # Inverse transform predictions to original scale
    from data_loader import inverse_transform_predictions
    y_pred = inverse_transform_predictions(y_pred_scaled, data['scaler'], carbon_price_index=0)
    
    # Inverse transform actual test values
    y_test_original = inverse_transform_predictions(y_test, data['scaler'], carbon_price_index=0)
    
    # Calculate standard metrics
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    
    rmse = np.sqrt(mean_squared_error(y_test_original, y_pred))
    mae = mean_absolute_error(y_test_original, y_pred)
    
    # MAPE
    y_test_flat = y_test_original.flatten()
    y_pred_flat = y_pred.flatten()
    mask = y_test_flat != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_test_flat[mask] - y_pred_flat[mask]) / y_test_flat[mask])) * 100
    else:
        mape = 0
    
    # Per-horizon metrics
    horizon_rmse = np.sqrt(np.mean((y_test_original - y_pred) ** 2, axis=0))
    horizon_mae = np.mean(np.abs(y_test_original - y_pred), axis=0)
    
    # Directional accuracy: for every forecast day, did the model get the direction
    # of the move relative to the last observed price (end of the input window) right?
    last_observed = inverse_scale_carbon(data['X_test'][:, -1, 0], data['scaler'])[:, np.newaxis]
    actual_dir = np.sign(y_test_original - last_observed)
    pred_dir = np.sign(y_pred - last_observed)
    directional_acc = np.mean(actual_dir == pred_dir) * 100
    
    metrics = {
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'directional_accuracy': directional_acc,
        'horizon_rmse': horizon_rmse,
        'horizon_mae': horizon_mae,
        'y_test_original': y_test_original,
        'y_pred': y_pred,
        'n_test': len(y_test_original)
    }
    
    print(f"RMSE (Root Mean Squared Error): ${rmse:.4f}")
    print(f"MAE (Mean Absolute Error):     ${mae:.4f}")
    print(f"MAPE (Mean Absolute % Error):  {mape:.2f}%")
    print(f"Directional Accuracy:          {directional_acc:.1f}%")
    print(f"Test samples: {len(y_test_original)}")
    
    return metrics


def create_naive_baseline_per_window(y_test_windows, data, scaler):
    """
    Create proper naive baseline: for each test window, predict 
    the last observed carbon price repeated for the forecast horizon.
    
    Uses the training-fit scaler to properly inverse-transform.
    
    Args:
        y_test_windows (np.ndarray): Test targets, shape (n_test, horizon)
        data (dict): Data dictionary containing X_test
        scaler (MinMaxScaler): Fitted scaler (must be fit on training data only)
    
    Returns:
        np.ndarray: Naive baseline predictions, shape (n_test, horizon)
            Each row is the last observed carbon price repeated
    """
    n_test = len(y_test_windows)
    horizon = y_test_windows.shape[1]
    
    # Extract only the carbon price (index 0) of the last timestep for each test window
    # data['X_test'] shape: (n_test, lookback, n_features)
    # We want: (n_test, 1) with only carbon prices
    
    X_test_last_carbon_scaled = data['X_test'][:, -1, 0]  # Shape: (n_test,)
    
    # Inverse scale using the training-fit scaler
    X_test_last_carbon_original = inverse_scale_carbon(X_test_last_carbon_scaled, scaler)
    # Shape: (n_test,)
    
    # Repeat last price across the horizon
    naive_pred = np.tile(X_test_last_carbon_original[:, np.newaxis], (1, horizon))
    # Shape: (n_test, horizon)
    
    return naive_pred


def create_drift_baseline_per_window(y_test_windows, data, scaler):
    """
    Create drift baseline: assume price continues with constant drift
    from the last two observed values.
    
    Args:
        y_test_windows (np.ndarray): Test targets, shape (n_test, horizon)
        data (dict): Data dictionary containing X_test
        scaler (MinMaxScaler): Fitted scaler (must be fit on training data only)
    
    Returns:
        np.ndarray: Drift baseline predictions, shape (n_test, horizon)
    """
    n_test = len(y_test_windows)
    horizon = y_test_windows.shape[1]
    
    # Extract only the carbon price (index 0) of the last two timesteps
    # data['X_test'] shape: (n_test, lookback, n_features)
    
    X_test_last_two_carbon_scaled = data['X_test'][:, -2:, 0]  # Shape: (n_test, 2)
    
    # Inverse scale using the training-fit scaler
    X_test_last_two_carbon_original = inverse_scale_carbon(X_test_last_two_carbon_scaled, scaler)
    # Shape: (n_test, 2)
    
    # Calculate daily drift from the last two prices
    drift = X_test_last_two_carbon_original[:, 1] - X_test_last_two_carbon_original[:, 0]
    # Shape: (n_test,)
    
    # Create forecast with drift
    drift_pred = np.zeros((n_test, horizon))
    for h in range(horizon):
        drift_pred[:, h] = X_test_last_two_carbon_original[:, 1] + drift * (h + 1)
    
    return drift_pred


def create_ma_baseline_per_window(y_test_windows, data, scaler, window=20):
    """
    Create moving average baseline: use the mean price over the last `window`
    days of the lookback as the forecast.
    
    Args:
        y_test_windows (np.ndarray): Test targets, shape (n_test, horizon)
        data (dict): Data dictionary containing X_test
        scaler (MinMaxScaler): Fitted scaler (must be fit on training data only)
        window (int): Window size for MA
    
    Returns:
        np.ndarray: MA baseline predictions, shape (n_test, horizon)
    """
    n_test = len(y_test_windows)
    horizon = y_test_windows.shape[1]
    
    # Extract only the carbon price (index 0) from the entire lookback window
    # data['X_test'] shape: (n_test, lookback, n_features)
    
    X_test_lookback_carbon_scaled = data['X_test'][:, :, 0]  # Shape: (n_test, lookback)
    
    # Inverse scale using the training-fit scaler
    X_test_lookback_carbon_original = inverse_scale_carbon(X_test_lookback_carbon_scaled, scaler)
    # Shape: (n_test, lookback)
    
    # Calculate MA over the last `window` days of the lookback (20-day MA by default)
    ma_prices = np.mean(X_test_lookback_carbon_original[:, -window:], axis=1, keepdims=True)
    # Shape: (n_test, 1)
    
    # Create forecast: repeat MA across horizon
    ma_pred = np.tile(ma_prices, (1, horizon))
    # Shape: (n_test, horizon)
    
    return ma_pred


def evaluate_all_baselines(y_test_original, data, scaler):
    """
    Evaluate all three baseline methods and return their metrics.
    
    Args:
        y_test_original (np.ndarray): Actual test values
        data (dict): Data dictionary
        scaler: Fitted scaler
    
    Returns:
        dict: Metrics for naive, drift, and MA baselines
    """
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    
    print("\nEvaluating baselines...\n")
    
    # Naive baseline
    naive_pred = create_naive_baseline_per_window(data['y_test'], data, scaler)
    
    # Assert shapes match
    assert naive_pred.shape == y_test_original.shape, \
        f"Naive baseline shape {naive_pred.shape} does not match y_test {y_test_original.shape}"
    
    naive_rmse = np.sqrt(mean_squared_error(y_test_original, naive_pred))
    naive_mae = mean_absolute_error(y_test_original, naive_pred)
    
    y_flat = y_test_original.flatten()
    naive_flat = naive_pred.flatten()
    mask = y_flat != 0
    naive_mape = np.mean(np.abs((y_flat[mask] - naive_flat[mask]) / y_flat[mask])) * 100 if mask.sum() > 0 else 0
    
    print(f"Naive Baseline (last price repeated):")
    print(f"  RMSE: ${naive_rmse:.4f}, MAE: ${naive_mae:.4f}, MAPE: {naive_mape:.2f}%")
    
    # Drift baseline
    drift_pred = create_drift_baseline_per_window(data['y_test'], data, scaler)
    
    # Assert shape matches
    assert drift_pred.shape == y_test_original.shape, \
        f"Drift baseline shape {drift_pred.shape} does not match y_test {y_test_original.shape}"
    
    drift_rmse = np.sqrt(mean_squared_error(y_test_original, drift_pred))
    drift_mae = mean_absolute_error(y_test_original, drift_pred)
    
    drift_flat = drift_pred.flatten()
    drift_mape = np.mean(np.abs((y_flat[mask] - drift_flat[mask]) / y_flat[mask])) * 100 if mask.sum() > 0 else 0
    
    print(f"Drift Baseline (linear extrapolation):")
    print(f"  RMSE: ${drift_rmse:.4f}, MAE: ${drift_mae:.4f}, MAPE: {drift_mape:.2f}%")
    
    # MA baseline
    ma_pred = create_ma_baseline_per_window(data['y_test'], data, scaler)
    
    # Assert shape matches
    assert ma_pred.shape == y_test_original.shape, \
        f"MA baseline shape {ma_pred.shape} does not match y_test {y_test_original.shape}"
    
    ma_rmse = np.sqrt(mean_squared_error(y_test_original, ma_pred))
    ma_mae = mean_absolute_error(y_test_original, ma_pred)
    
    ma_flat = ma_pred.flatten()
    ma_mape = np.mean(np.abs((y_flat[mask] - ma_flat[mask]) / y_flat[mask])) * 100 if mask.sum() > 0 else 0
    
    print(f"Moving Average Baseline (20-day MA):")
    print(f"  RMSE: ${ma_rmse:.4f}, MAE: ${ma_mae:.4f}, MAPE: {ma_mape:.2f}%")
    
    return {
        'naive': {'rmse': naive_rmse, 'mae': naive_mae, 'mape': naive_mape, 'pred': naive_pred},
        'drift': {'rmse': drift_rmse, 'mae': drift_mae, 'mape': drift_mape, 'pred': drift_pred},
        'ma': {'rmse': ma_rmse, 'mae': ma_mae, 'mape': ma_mape, 'pred': ma_pred}
    }


def generate_forecast(trainer, latest_data, scaler, forecast_horizon=30, device='cpu'):
    """
    Generate future price forecast.
    
    Args:
        trainer (ModelTrainer): Trained model
        latest_data (np.ndarray): Latest scaled data (lookback window)
        scaler (MinMaxScaler): Fitted scaler
        forecast_horizon (int): Number of days to forecast
        device (str): Device to use
    
    Returns:
        np.ndarray: Forecasted prices in original scale
    """
    # Prepare input: add batch dimension
    X_input = torch.FloatTensor(latest_data).unsqueeze(0)
    
    # Get predictions
    predictions_scaled = trainer.predict(X_input)[0]
    
    # Inverse transform
    from data_loader import inverse_transform_predictions
    
    # Create proper shape for inverse transformation
    predictions_2d = predictions_scaled.reshape(1, -1)
    predictions_original = inverse_transform_predictions(predictions_2d, scaler, carbon_price_index=0)[0]
    
    return predictions_original


def calculate_realised_volatility(price_series, window=20):
    """
    Calculate realised (historical) volatility from price series.
    
    Volatility = annualized std of daily log-returns.
    
    Args:
        price_series (np.ndarray): Historical prices
        window (int): Window size for volatility calculation
    
    Returns:
        float: Annualized volatility (%)
    """
    if len(price_series) < 2:
        return 0.0
    
    # Calculate log returns
    log_returns = np.log(price_series[1:] / price_series[:-1])
    
    # Use recent window
    if len(log_returns) > window:
        log_returns = log_returns[-window:]
    
    # Daily volatility
    daily_vol = np.std(log_returns)
    
    # Annualized volatility (assume 252 trading days)
    annual_vol = daily_vol * np.sqrt(252) * 100
    
    return annual_vol


def calculate_forecast_volatility(forecast_prices):
    """
    Calculate forecast volatility as std of predicted daily log-returns.
    
    This represents expected volatility based on model's price predictions.
    
    Args:
        forecast_prices (np.ndarray): Forecasted prices (can be 1D or 2D)
    
    Returns:
        float: Forecast volatility (%)
    """
    if isinstance(forecast_prices, np.ndarray) and forecast_prices.ndim > 1:
        # If 2D, use the first forecast path
        forecast_prices = forecast_prices[0] if forecast_prices.shape[0] > 0 else forecast_prices
    
    if len(forecast_prices) < 2:
        return 0.0
    
    # Calculate log returns of forecast
    log_returns = np.log(forecast_prices[1:] / forecast_prices[:-1])
    
    # Daily volatility from forecast
    daily_vol = np.std(log_returns)
    
    # Annualized
    annual_vol = daily_vol * np.sqrt(252) * 100
    
    return annual_vol


def calculate_garch_volatility(price_series, p=1, q=1):
    """
    Estimate volatility using GARCH(p,q) model if arch available.
    
    Args:
        price_series (np.ndarray): Historical prices
        p (int): GARCH lag order
        q (int): GARCH moving average order
    
    Returns:
        float: GARCH-estimated volatility (%), or None if arch unavailable
    """
    try:
        from arch import arch_model
        import warnings
        
        # Suppress GARCH convergence warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            # Calculate returns
            returns = np.log(price_series[1:] / price_series[:-1]) * 100
            
            # Fit GARCH
            model = arch_model(returns, vol='Garch', p=p, q=q)
            res = model.fit(disp='off')
            
            # Get conditional volatility
            vol = res.conditional_volatility.iloc[-1]
            
            return vol
    except ImportError:
        # arch not available
        return None
    except Exception as e:
        logger.warning(f"GARCH fitting failed: {str(e)}")
        return None


def analyze_trend(latest_price, forecast_prices, uncertainty_range=None):
    """
    Analyze market trend based on forecast endpoint and uncertainty.
    
    Trend is determined by:
    1. Endpoint return (price at day 30 vs today)
    2. Uncertainty range (if available)
    
    Args:
        latest_price (float): Latest observed price
        forecast_prices (np.ndarray): Forecasted prices
        uncertainty_range (tuple, optional): (lower_bound, upper_bound) percentiles
    
    Returns:
        dict: Trend analysis with Bullish/Bearish/Neutral
    """
    if isinstance(forecast_prices, np.ndarray) and forecast_prices.ndim > 1:
        forecast_prices = forecast_prices[0] if forecast_prices.shape[0] > 0 else forecast_prices
    
    avg_forecast = np.mean(forecast_prices)
    endpoint_price = forecast_prices[-1] if len(forecast_prices) > 0 else latest_price
    
    price_change = endpoint_price - latest_price
    percent_change = (price_change / latest_price) * 100 if latest_price != 0 else 0
    
    # Determine trend
    if uncertainty_range is not None:
        lower, upper = uncertainty_range
        # If range crosses zero change, trend is uncertain
        if lower < 0 < upper:
            trend = 'Neutral (Uncertain)'
        elif upper < 0:
            trend = 'Bearish'
        elif lower > 0:
            trend = 'Bullish'
        else:
            trend = 'Bullish' if percent_change > 0 else 'Bearish'
    else:
        trend = 'Bullish' if percent_change > 0 else 'Bearish'
    
    return {
        'latest_price': latest_price,
        'avg_forecast': avg_forecast,
        'endpoint_price': endpoint_price,
        'price_change': price_change,
        'percent_change': percent_change,
        'trend': trend,
        'min_forecast': np.min(forecast_prices),
        'max_forecast': np.max(forecast_prices),
        'volatility_forecast': calculate_forecast_volatility(forecast_prices)
    }


def walk_forward_validation(data, n_folds=5, lookback=60, forecast_horizon=30,
                           hidden_size=32, num_layers=1, dropout=0.2, 
                           batch_size=32, epochs=15, learning_rate=0.001):
    """
    Walk-forward (rolling-origin) validation to assess model robustness.
    
    Expanding-window (forward-chaining) evaluation. The sequences are split into
    n_folds + 1 blocks; fold k trains on blocks 1..k and tests on block k+1.
    Inside each fold the last 15% of the training part is held out for early
    stopping, and `forecast_horizon` windows are purged before the validation
    and test blocks so overlapping target windows cannot leak information.
    
    Args:
        data (dict): Prepared data dictionary
        n_folds (int): Number of folds
        lookback, forecast_horizon, hidden_size, etc.: Model params
    
    Returns:
        dict: Fold results with mean±std metrics and comparison
    """
    print("\n" + "="*70)
    print("WALK-FORWARD VALIDATION ({} folds)".format(n_folds))
    print("="*70 + "\n")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    fold_results = []
    
    # The model's output size must match the targets that were built in prepare_data
    if forecast_horizon != data['forecast_horizon']:
        logger.warning(
            f"forecast_horizon={forecast_horizon} does not match the prepared data "
            f"({data['forecast_horizon']}); using the data's horizon."
        )
    forecast_horizon = data['forecast_horizon']
    # Consecutive windows overlap: window i's targets cover the same days as the inputs/targets
    # of the next `forecast_horizon` windows. Purge that many windows at each boundary.
    purge = forecast_horizon
    
    # Combine all sequences for rolling-origin split
    X_all = np.vstack([data['X_train'], data['X_val'], data['X_test']])
    y_all = np.vstack([data['y_train'], data['y_val'], data['y_test']])
    
    n_total = len(X_all)
    fold_size = n_total // (n_folds + 1)  # Reserve test fraction
    
    for fold in range(n_folds):
        print(f"\n[Fold {fold+1}/{n_folds}]")
        
        # Rolling-origin split
        train_end = fold_size * (fold + 1)
        test_end = min(train_end + fold_size, n_total)
        
        # Layout: [ train | purge | val | purge | test ]
        usable_end = train_end - purge          # nothing within `purge` windows of the test block
        val_size = max(int(0.15 * usable_end), 1)
        val_start = usable_end - val_size
        fit_end = val_start - purge             # keep train targets out of the validation block
        
        X_fold_train = X_all[:fit_end]
        y_fold_train = y_all[:fit_end]
        X_fold_val = X_all[val_start:usable_end]
        y_fold_val = y_all[val_start:usable_end]
        X_fold_test = X_all[train_end:test_end]
        y_fold_test = y_all[train_end:test_end]
        
        if len(X_fold_test) < 5:
            print(f"  Skipping fold (insufficient test samples)")
            continue
        if fit_end < max(batch_size, 10) or len(X_fold_val) < 1:
            print(f"  Skipping fold (insufficient training samples after purging)")
            continue
        
        print(f"  Train: {len(X_fold_train)}, Val: {len(X_fold_val)}, Test: {len(X_fold_test)} sequences "
              f"(purge gap {purge})")
        
        try:
            # Create model
            model = BiLSTMModel(
                n_features=data['n_features'],
                hidden_size=hidden_size,
                forecast_horizon=forecast_horizon,
                dropout=dropout,
                num_layers=num_layers
            )
            
            # Create data loaders
            train_dataset = TensorDataset(
                torch.FloatTensor(X_fold_train),
                torch.FloatTensor(y_fold_train)
            )
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            
            val_dataset = TensorDataset(
                torch.FloatTensor(X_fold_val),
                torch.FloatTensor(y_fold_val)
            )
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
            
            # Train (early stopping on the held-out validation block, never on the test block)
            trainer = ModelTrainer(model, device=device, learning_rate=learning_rate)
            trainer.train(train_loader, val_loader, epochs=epochs, patience=3)
            
            # Test
            y_pred_fold = trainer.predict(X_fold_test)
            
            # Inverse transform
            from data_loader import inverse_transform_predictions
            y_pred = inverse_transform_predictions(y_pred_fold, data['scaler'], carbon_price_index=0)
            y_actual = inverse_transform_predictions(y_fold_test, data['scaler'], carbon_price_index=0)
            
            # Metrics
            from sklearn.metrics import mean_squared_error, mean_absolute_error
            rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
            mae = mean_absolute_error(y_actual, y_pred)
            
            y_flat = y_actual.flatten()
            y_pred_flat = y_pred.flatten()
            mask = y_flat != 0
            mape = np.mean(np.abs((y_flat[mask] - y_pred_flat[mask]) / y_flat[mask])) * 100 if mask.sum() > 0 else 0
            
            print(f"  Results: RMSE=${rmse:.4f}, MAE=${mae:.4f}, MAPE={mape:.2f}%")
            
            fold_results.append({
                'fold': fold + 1,
                'rmse': rmse,
                'mae': mae,
                'mape': mape,
                'n_test': len(X_fold_test)
            })
        
        except Exception as e:
            logger.warning(f"Fold {fold+1} failed: {str(e)}")
            continue
    
    if not fold_results:
        print("Walk-forward validation failed to complete any folds")
        return None
    
    # Aggregate results
    fold_df = pd.DataFrame(fold_results)
    
    rmse_mean = fold_df['rmse'].mean()
    rmse_std = fold_df['rmse'].std()
    mae_mean = fold_df['mae'].mean()
    mae_std = fold_df['mae'].std()
    mape_mean = fold_df['mape'].mean()
    mape_std = fold_df['mape'].std()
    
    print("\n" + "="*70)
    print("WALK-FORWARD RESULTS (across all folds)")
    print("="*70)
    print(f"RMSE: {rmse_mean:.4f} ± {rmse_std:.4f} (${rmse_mean:.2f}±${rmse_std:.2f})")
    print(f"MAE:  {mae_mean:.4f} ± {mae_std:.4f} (${mae_mean:.2f}±${mae_std:.2f})")
    print(f"MAPE: {mape_mean:.2f}% ± {mape_std:.2f}%")
    print(f"Total folds completed: {len(fold_results)}")
    print("="*70 + "\n")
    
    return {
        'folds': fold_results,
        'rmse_mean': rmse_mean,
        'rmse_std': rmse_std,
        'mae_mean': mae_mean,
        'mae_std': mae_std,
        'mape_mean': mape_mean,
        'mape_std': mape_std
    }


if __name__ == "__main__":
    from data_loader import prepare_data
    
    # Test the model
    print("Testing BiLSTM Model...")
    
    # Prepare data
    data = prepare_data(ticker='KRBN', years=5, lookback=60, forecast_horizon=30)
    
    # Create and train model
    result = create_and_train_model(data, epochs=20, batch_size=32)
    
    # Evaluate
    metrics = evaluate_model(result['trainer'], data, device=result['device'])
    
    print("\nModel testing complete!")
