"""
Quick test script to verify all components work.
"""

import sys
import torch
import numpy as np
import pandas as pd
import io

# Fix encoding for Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("=" * 60)
print("CARBON FORECASTER - COMPONENT TEST")
print("=" * 60)

# Test 1: Import all modules
print("\n[1/4] Testing imports...")
try:
    from data_loader import prepare_data, inverse_transform_predictions
    from model import create_and_train_model, evaluate_model, generate_forecast, analyze_trend
    import streamlit as st
    print("[OK] All imports successful")
except Exception as e:
    print(f"[FAIL] Import failed: {e}")
    sys.exit(1)

# Test 2: Download and prepare data
print("\n[2/4] Testing data preparation (downloading 1 year of KRBN data)...")
try:
    data = prepare_data(ticker='KRBN', years=1, lookback=60, forecast_horizon=30)
    print(f"[OK] Data prepared successfully")
    print(f"   - Training samples: {len(data['X_train'])}")
    print(f"   - Validation samples: {len(data['X_val'])}")
    print(f"   - Test samples: {len(data['X_test'])}")
    print(f"   - Latest carbon price: ${data['latest_carbon_price']:.2f}")
except Exception as e:
    print(f"[FAIL] Data preparation failed: {e}")
    sys.exit(1)

# Test 3: Train model
print("\n[3/4] Testing model training (5 epochs, short run for testing)...")
try:
    model_result = create_and_train_model(data, epochs=5, batch_size=32)
    print(f"[OK] Model training successful")
    print(f"   - Device: {model_result['device']}")
    print(f"   - Best validation loss: {model_result['history']['best_val_loss']:.6f}")
except Exception as e:
    print(f"[FAIL] Model training failed: {e}")
    sys.exit(1)

# Test 4: Evaluate and forecast
print("\n[4/4] Testing evaluation and forecasting...")
try:
    metrics = evaluate_model(model_result['trainer'], data, device=model_result['device'])
    print(f"[OK] Model evaluation successful")
    print(f"   - RMSE: ${metrics['rmse']:.4f}")
    print(f"   - MAE: ${metrics['mae']:.4f}")
    print(f"   - MAPE: {metrics['mape']:.2f}%")
    
    forecast = generate_forecast(
        model_result['trainer'],
        data['latest_scaled_data'],
        data['scaler'],
        forecast_horizon=30,
        device=model_result['device']
    )
    
    trend = analyze_trend(data['latest_carbon_price'], forecast)
    print(f"[OK] Forecasting successful")
    print(f"   - Latest price: ${trend['latest_price']:.2f}")
    print(f"   - 30-day avg forecast: ${trend['avg_forecast']:.2f}")
    print(f"   - Expected change: {trend['percent_change']:+.2f}%")
    print(f"   - Trend: {trend['trend']}")
    
except Exception as e:
    print(f"[FAIL] Evaluation/Forecasting failed: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("[PASS] ALL TESTS PASSED!")
print("=" * 60)
print("\nYour Carbon Forecaster is ready to use!")
print("Run: streamlit run app.py")
print("=" * 60)
