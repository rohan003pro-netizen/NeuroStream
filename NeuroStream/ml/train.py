import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam

# Constants
SEQUENCE_LENGTH = 5  # 5-second sliding window
PREDICTION_STEPS = 3  # Predict 3 seconds into the future
NUM_SAMPLES = 10000  # Number of simulated seconds

def generate_synthetic_data(num_samples=10000):
    """
    Generates synthetic network telemetry data.
    Simulates base conditions, network drops, and congestion spikes.
    """
    print(f"Generating {num_samples} seconds of synthetic telemetry data...")
    
    # Base network conditions (good connection)
    rtt_ms = np.random.normal(30, 5, num_samples)  # 30ms +/- 5ms
    packet_loss_pct = np.abs(np.random.normal(0, 0.1, num_samples))  # ~0% loss
    buffer_health_sec = np.random.normal(5.0, 0.5, num_samples)  # 5 seconds of buffer
    bandwidth_mbps = np.random.normal(50.0, 5.0, num_samples)  # 50 Mbps base
    
    # Simulate events
    # Create a dataset that is 100% random slider changes (no baseline imbalance)
    # This prevents the AI from falling into a local minimum where it predicts 50 Mbps for everything
    for event_idx in range(0, num_samples - 100, 100):
        duration = 100
        
        # Simulate the user dragging the slider to a random quality (5% to 100%)
        target_q = np.random.uniform(0.05, 1.0)
        
        rtt_val = 20 + (1 - target_q) * 780
        loss_val = (1 - target_q) * 20
        buffer_val = 0.5 + target_q * 4.5
        bw_val = target_q * 50
        
        # Telemetry spikes instantly
        rtt_ms[event_idx:event_idx+duration] = np.random.normal(rtt_val, 10, duration)
        packet_loss_pct[event_idx:event_idx+duration] = np.random.normal(loss_val, 1, duration)
        buffer_health_sec[event_idx:event_idx+duration] = np.random.normal(buffer_val, 0.1, duration)
        
        # Bandwidth collapses exactly 3 seconds AFTER the telemetry spikes!
        # The first 3 seconds use the previous bandwidth (from before the loop, or 50)
        bw_drop_idx = min(event_idx + 3, num_samples - 1)
        bw_duration = max(duration - 3, 1)
        bandwidth_mbps[bw_drop_idx:bw_drop_idx+bw_duration] = np.random.normal(bw_val, 1.0, bw_duration)

    # Clean up bounds
    rtt_ms = np.clip(rtt_ms, 1, 1000)
    packet_loss_pct = np.clip(packet_loss_pct, 0, 100)
    buffer_health_sec = np.clip(buffer_health_sec, 0, 10)
    bandwidth_mbps = np.clip(bandwidth_mbps, 0, 1000)

    df = pd.DataFrame({
        'rtt_ms': rtt_ms,
        'packet_loss_pct': packet_loss_pct,
        'buffer_health_sec': buffer_health_sec,
        'bandwidth_mbps': bandwidth_mbps
    })
    
    return df

def create_sequences(data, target, seq_length, pred_steps):
    """
    Creates sequences for the LSTM.
    X: [t-4, t-3, t-2, t-1, t] (shape: [samples, seq_length, features])
    Y: [t+pred_steps] (shape: [samples, 1])
    """
    X = []
    y = []
    
    for i in range(len(data) - seq_length - pred_steps):
        # The input window
        window = data[i:(i + seq_length)]
        X.append(window)
        # The target prediction 3 steps ahead
        y.append(target[i + seq_length + pred_steps - 1])
        
    return np.array(X), np.array(y)

def main():
    print("--- NeuroStream AI Brain Training ---")
    
    # 1. Generate Data
    df = generate_synthetic_data(NUM_SAMPLES)
    
    # Features (Inputs) and Target (Output)
    # We use telemetry + PAST bandwidth as features to predict FUTURE bandwidth
    feature_cols = ['rtt_ms', 'packet_loss_pct', 'buffer_health_sec', 'bandwidth_mbps']
    target_col = 'bandwidth_mbps'
    
    features = df[feature_cols].values
    target = df[target_col].values
    
    # 2. Preprocess Data
    print("Normalizing data with MinMaxScaler...")
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)
    
    print(f"Creating sequences (Window: {SEQUENCE_LENGTH}s, Prediction: +{PREDICTION_STEPS}s)...")
    X, y = create_sequences(features_scaled, target, SEQUENCE_LENGTH, PREDICTION_STEPS)
    
    # Split into train/test (80/20)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    
    # 3. Build Model
    print("Building Stacked LSTM Model...")
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(SEQUENCE_LENGTH, len(feature_cols))),
        LSTM(32, return_sequences=False),
        Dense(16, activation='relu'),
        Dense(1, activation='linear')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    model.summary()
    
    # 4. Train Model
    print("Starting training (10 epochs for demo)...")
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=10,
        batch_size=64,
        verbose=1
    )
    
    # 5. Save Models
    backend_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'backend')
    models_dir = os.path.join(backend_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    model_path = os.path.join(models_dir, 'neurostream_lstm.keras')
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    
    print(f"\nSaving model to: {model_path}")
    model.save(model_path)
    
    print(f"Saving scaler to: {scaler_path}")
    joblib.dump(scaler, scaler_path)
    
    print("AI Brain Training Complete!")

if __name__ == "__main__":
    main()
