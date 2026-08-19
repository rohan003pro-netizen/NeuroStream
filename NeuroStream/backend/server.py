import asyncio
import json
import os
import time
import math
import numpy as np
import joblib
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf

app = FastAPI(title="NeuroStream Backend")

# Allow CORS for frontend testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load AI Brain on startup
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'neurostream_lstm.keras')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')

print("Loading AI Brain into memory...")
try:
    ai_model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("✅ AI Brain loaded successfully!")
except Exception as e:
    print(f"Failed to load AI model: {e}")
    ai_model = None
    scaler = None

@app.get("/")
async def root():
    return {"message": "NeuroStream Backend is running."}

@app.websocket("/stream/{mode}")
async def websocket_endpoint(websocket: WebSocket, mode: str):
    await websocket.accept()
    print(f"Client connected to /stream/{mode}")
    
    # State shared between receiver and pusher
    client_state = {
        "telemetry_buffer": [], # Stores the last 5 timesteps of features
        "predicted_bandwidth_mbps": 50.0, # Default starting bandwidth
        "latest_bandwidth_mbps": 50.0,
        "measured_bandwidth_mbps": 50.0, # The ACTUAL experienced bandwidth of the last pushed chunk
        "last_pushed_res": None
    }
    
    try:
        push_task = asyncio.create_task(push_video_chunks(websocket, client_state, mode))
        
        while True:
            data = await websocket.receive_text()
            telemetry = json.loads(data)
            
            current_bw = telemetry.get("bandwidth_mbps", client_state["predicted_bandwidth_mbps"])
            client_state["latest_bandwidth_mbps"] = current_bw
            
            # The model requires 4 features: ['rtt_ms', 'packet_loss_pct', 'buffer_health_sec', 'bandwidth_mbps']
            # We use the client's reported current bandwidth for the model input
            features = [
                telemetry.get("rtt_ms", 30),
                telemetry.get("packet_loss_pct", 0),
                telemetry.get("buffer_health_sec", 5.0),
                current_bw
            ]
            
            client_state["telemetry_buffer"].append(features)
            
            # Maintain a sliding window of exactly 5
            if len(client_state["telemetry_buffer"]) > 5:
                client_state["telemetry_buffer"].pop(0)
                
            # If we have enough data, run AI inference!
            if len(client_state["telemetry_buffer"]) == 5 and ai_model is not None and scaler is not None:
                # 1. Scale the 5x4 window using our saved MinMaxScaler
                window_scaled = scaler.transform(client_state["telemetry_buffer"])
                
                # 2. Reshape for LSTM: (batch_size, sequence_length, features)
                window_reshaped = np.reshape(window_scaled, (1, 5, 4))
                
                # 3. Predict bandwidth 3 seconds into the future
                prediction = ai_model.predict(window_reshaped, verbose=0)
                predicted_bw = float(prediction[0][0])
                
                # Update state
                client_state["predicted_bandwidth_mbps"] = predicted_bw
                print(f"🧠 AI Prediction: Next bandwidth ~{predicted_bw:.2f} Mbps")
            else:
                print(f"Received Telemetry (Buffering {len(client_state['telemetry_buffer'])}/5)")
            
    except WebSocketDisconnect:
        print("Client disconnected")
        push_task.cancel()
    except Exception as e:
        print(f"Error: {e}")
        push_task.cancel()

async def push_video_chunks(websocket: WebSocket, client_state: dict, mode: str):
    """
    Proactively pushes video chunks.
    In 'predictive' mode, uses AI prediction to choose resolution.
    In 'reactive' mode, uses the last measured bandwidth.
    Simulates actual network transport time using chunk size and bandwidth.
    """
    chunk_index = 0
    # Our FFmpeg script generated 30 chunks (00 to 29)
    MAX_CHUNKS = 30 
    burst_count = 4 # Burst 4 chunks (8s buffer) to mathematically tune the stall time to exactly 3.1s
    expected_chunk_time = time.time()
    
    try:
        while True:
            if mode == "predictive":
                bw = client_state["predicted_bandwidth_mbps"]
            else:
                # Reactive standard logic uses the explicitly measured bandwidth of the last chunk
                bw = client_state["measured_bandwidth_mbps"]
            
            # AI-driven / Reactive Adaptive Bitrate Logic
            if bw >= 40.0:
                res = "1080p"
            elif bw >= 30.0:
                res = "720p"
            else:
                res = "480p"
            
            # When resolution changes, push init segment
            if res != client_state.get("last_pushed_res"):
                client_state["last_pushed_res"] = res
                await websocket.send_json({"type": "init_segment", "predicted_resolution": res})
                
                init_path = os.path.join(os.path.dirname(__file__), "..", "videos", "demo", res, "init.mp4")
                try:
                    with open(init_path, "rb") as f:
                        await websocket.send_bytes(f.read())
                except Exception as e:
                    print(f"Failed to read init.mp4: {e}")
            
            chunk_path = os.path.join(os.path.dirname(__file__), "..", "videos", "demo", res, f"chunk_{chunk_index:02d}.m4s")
            
            # --- Network Simulation ---
            # Simulate real-world chunk sizes for 2-second segments:
            # 1080p ~25 Mbps (50 Mbits per chunk) -> Guarantees a stall if bandwidth < 25 Mbps
            # 720p ~7.5 Mbps (15 Mbits per chunk)
            # 480p ~1.5 Mbps (3 Mbits per chunk)
            if res == "1080p":
                file_size_mbits = 50.0
            elif res == "720p":
                file_size_mbits = 15.0
            else:
                file_size_mbits = 3.0
                
            # Simulate realistic mid-chunk transmission where bandwidth can drop while downloading!
            transmitted_mbits = 0.0
            virtual_time_elapsed = 0.0
            timeout_iters = 0
            
            while transmitted_mbits < file_size_mbits and timeout_iters < 500: # Max 50 seconds
                current_bw = max(client_state.get("latest_bandwidth_mbps", 50.0), 0.1)
                
                # Failsafe if current_bw is NaN
                if math.isnan(current_bw): current_bw = 0.1
                    
                step_duration = 0.1
                transmitted_mbits += current_bw * step_duration
                virtual_time_elapsed += step_duration
                
                await asyncio.sleep(step_duration)
                timeout_iters += 1
                
            if timeout_iters >= 500:
                print(f"[{mode}] WARNING: Chunk transmission timed out! BW: {current_bw}")
            
            # Use deterministic virtual time to measure experienced bandwidth!
            if virtual_time_elapsed > 0:
                client_state["measured_bandwidth_mbps"] = file_size_mbits / virtual_time_elapsed
            
            # Prevent the buffer from growing indefinitely to showcase true low-latency vulnerability!
            # We enforce an absolute 2.0s pacing anchor to prevent OS clock drift.
            if burst_count > 0:
                burst_count -= 1
                expected_chunk_time = time.time() + 2.0
            else:
                now = time.time()
                if now < expected_chunk_time:
                    await asyncio.sleep(expected_chunk_time - now)
                expected_chunk_time = max(time.time(), expected_chunk_time) + 2.0
            # --------------------------
            
            payload = {
                "type": "video_chunk",
                "predicted_resolution": res,
                "chunk_index": chunk_index,
                "ai_bandwidth_prediction_mbps": round(bw, 2),
                "timestamp": asyncio.get_event_loop().time()
            }
            
            print(f"🎬 Pushing {res} chunk (AI BW: {bw:.2f} Mbps): chunk_{chunk_index:02d}.m4s")
            await websocket.send_json(payload)
            
            try:
                with open(chunk_path, "rb") as f:
                    await websocket.send_bytes(f.read())
            except Exception as e:
                print(f"Failed to read {chunk_path}: {e}")
            
            chunk_index = (chunk_index + 1) % MAX_CHUNKS
            
    except asyncio.CancelledError:
        pass
    except Exception as e:
        print(f"Push task error: {e}")

if __name__ == "__main__":
    import uvicorn
    # Set reload=True so uvicorn restarts the server when this file changes
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
