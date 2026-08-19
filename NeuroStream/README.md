# NeuroStream

A predictive, server-side push video streaming architecture designed for ultra-low latency and zero-stall playback. Instead of the traditional HTTP client pull model, NeuroStream pushes video chunks to clients based on AI bandwidth predictions.

## Architecture

1. **Client**: HTML5 player using MSE (Media Source Extensions). Streams real-time telemetry back to the server.
2. **Server**: FastAPI + WebSockets. Acts as a full-duplex conduit between client telemetry, AI prediction, and video pushing.
3. **AI Brain**: Stacked LSTM model that predicts available bandwidth.

## Directory Structure

```text
NeuroStream/
├── backend/
│   ├── server.py          # FastAPI application & WebSocket endpoint
│   ├── models/            # (Future) Saved TensorFlow/Keras models
│   └── data/              # (Future) Telemetry datasets for training
├── frontend/
│   ├── index.html         # Basic vanilla JS client and UI
│   └── js/                # (Future) MSE logic and players
├── ml/
│   ├── train.py           # (Future) Training script for LSTM
│   └── notebooks/         # (Future) Jupyter notebooks for data exploration
├── videos/
│   └── demo/              # (Future) Pre-sliced video chunks (.ts / .m4s)
│       ├── 1080p/
│       ├── 720p/
│       └── 480p/
├── requirements.txt       # Python dependencies
└── README.md
```

## Quickstart Setup

1. **Create Virtual Environment & Install Dependencies:**
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Run the Backend Server:**
   ```bash
   cd backend
   python server.py
   ```
   *The server runs with auto-reload at `http://0.0.0.0:8000`*

3. **Run the Client:**
   Simply double click `frontend/index.html` to open it in a modern web browser.
   You will see the simulated telemetry being sent to the server and dummy video chunk paths being pushed to the client.
