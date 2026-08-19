# NeuroStream: Project Defense & Future Roadmap

This document contains the core arguments for defending the project's superiority against VOD platforms like Netflix, as well as the complete architectural roadmap for upgrading this Proof of Concept into a real-world "Local Plex" Media Server.

---

## Part 1: Project Defense (NeuroStream vs. Netflix/YouTube)

**How is your project better than Netflix or YouTube?**

Netflix and YouTube are primarily **Video-on-Demand (VOD)** platforms. Because their videos are pre-recorded, they can afford to download the video much faster than you watch it, allowing the player to build up a massive 2-to-3 minute safety buffer. Because they have this huge buffer, their traditional 'Reactive' streaming logic works perfectly—if the network drops for 30 seconds, you never notice because the buffer saves you.

However, in **Strict Low-Latency Live Streaming**—like Cloud Gaming, Live Sports broadcasts, or Interactive Video Conferencing (Zoom)—you **cannot** build a 2-minute buffer because the video is being generated in real-time. If you buffer, you introduce delay, ruining the live experience. 

In these low-latency environments, Netflix's 'Reactive' logic fundamentally breaks. If the network suddenly drops, the player immediately stalls because it doesn't have a massive buffer to rely on. 

**NeuroStream is superior for Live Streaming because:**
1. **Predictive over Reactive:** Instead of reacting to a drop *after* it happens, the LSTM AI monitors router telemetry (RTT spikes and packet loss) to predict congestion 3 seconds *before* the bandwidth collapses, downshifting proactively and preventing the stall entirely.
2. **WebSocket Server-Push:** Netflix relies on the client constantly sending HTTP requests for the next chunk. NeuroStream uses a persistent WebSocket connection where the server runs the AI and instantly *pushes* the video to the client, eliminating the round-trip request latency.

---

## Part 2: Real-World Upgrade Roadmap (The "Local Plex" Server)

To upgrade this Proof of Concept into a real-world software product, we will transform it into a dynamic media server (Option 2). You will be able to add your own `.mp4` movies, process them, and stream them over your local Wi-Fi to any device using the AI predictive engine.

### 1. The Media Library (Storage)
We will create a new directory structure: `videos/library/`. 
You can drop any `.mp4` movie files into this folder.

### 2. The Processing Engine (Backend)
Currently, `process_video.py` only generates a synthetic 60s test video. We will upgrade it so that it scans the `videos/library/` folder.
- If it finds a new movie (e.g., `spiderman.mp4`), it will automatically use FFmpeg to slice it into the required 1080p, 720p, and 480p `.m4s` chunks and store them in a dedicated folder for that movie.

### 3. Dynamic Streaming (FastAPI)
Currently, `server.py` only streams the hardcoded "demo" chunks. We will upgrade the WebSocket endpoint to accept a `video_id`:
- New Endpoint: `ws://localhost:8000/stream/{mode}/{video_id}`
- The server will dynamically read the chunks for the specific movie you requested and stream them to you.
- It will automatically detect how many chunks the movie has (so it supports movies of any length, not just 60 seconds) and will gracefully end the stream when the movie is over instead of endlessly looping.

### 4. The Netflix-Style Frontend (UI)
We will build a brand new UI in `index.html`:
- **Home Screen:** When you open the page, it will make a REST API call to `/api/videos` to fetch a list of all processed movies in your library. It will display them as clickable thumbnails.
- **Player Screen:** When you click a movie, it will transition to the streaming dashboard. We will keep the side-by-side Predictive vs. Traditional comparison so you can continue to prove the AI's superiority on real movies!
