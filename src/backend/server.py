import asyncio
import json
import os
import sys
import threading
from pathlib import Path

import cv2
from aiohttp import web
from aiortc import (
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)
from av import VideoFrame

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR / "src" / "dit"))

from inference import WorldForgeInference

VIDEO_PATH = BASE_DIR / "outputs" / "generated_sequence" / "worldforge_generated.mp4"

pcs = set()
engine = None
latest_frame = None
inference_lock = threading.Lock()

VALID_ACTIONS = {
    "MOVE_FORWARD": [1, 0, 0, 0],
    "TURN_LEFT": [0, 1, 0, 0],
    "TURN_RIGHT": [0, 0, 1, 0],
    "MOVE_BACKWARD": [0, 0, 0, 1],
    "IDLE": [0, 0, 0, 0],
}

def generate_locked(action):
    global latest_frame

    with inference_lock:
        frame = engine.generate_frame(action)
        latest_frame = frame.copy()

    return frame

async def generate_action_frame(action):
    try:
        print("Generating frame for:", action)
        await asyncio.to_thread(generate_locked, action)
        print("Generated frame updated for:", action)
    except Exception as error:
        print("Frame generation error:", error)

@web.middleware
async def cors_middleware(request, handler):
    if request.method == "OPTIONS":
        response = web.Response()
    else:
        response = await handler(request)

    response.headers["Access-Control-Allow-Origin"] = "http://localhost:5173"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response

class RobotVideoTrack(VideoStreamTrack):
    def __init__(self):
        super().__init__()
        self.cap = cv2.VideoCapture(str(VIDEO_PATH))

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

        print("WorldForge generated video track initialized")

    async def recv(self):
        pts, time_base = await self.next_timestamp()

        if latest_frame is not None:
            frame = latest_frame.copy()
        else:
            success, frame = self.cap.read()

            if not success:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                success, frame = self.cap.read()

            if not success:
                raise RuntimeError("Could not read fallback video frame")

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        frame = cv2.resize(frame, (640, 480))

        video_frame = VideoFrame.from_ndarray(
            frame,
            format="rgb24"
        )
        video_frame.pts = pts
        video_frame.time_base = time_base

        return video_frame

    def stop(self):
        if self.cap.isOpened():
            self.cap.release()
        super().stop()

async def offer(request):
    params = await request.json()
    pc = RTCPeerConnection()
    pcs.add(pc)

    print("New WebRTC connection created")

    @pc.on("datachannel")
    def on_datachannel(channel):
        print("DataChannel received:", channel.label)

        @channel.on("open")
        def on_open():
            print("Action DataChannel is OPEN")

        @channel.on("close")
        def on_close():
            print("Action DataChannel closed")

        @channel.on("message")
        def on_message(message):
            try:
                if isinstance(message, bytes):
                    message = message.decode("utf-8")

                data = json.loads(message)

                if data.get("type") != "action":
                    return

                action = data.get("action", "IDLE")
                vector = data.get("vector", [0, 0, 0, 0])
                sent_at = data.get("sent_at")

                if action not in VALID_ACTIONS:
                    print("Invalid action:", action)
                    return

                if (
                    not isinstance(vector, list)
                    or len(vector) != 4
                    or any(
                        not isinstance(v, (int, float))
                        or isinstance(v, bool)
                        for v in vector
                    )
                ):
                    print("Invalid vector:", vector)
                    return

                print("Action received:", action)
                print("Action vector:", vector)

                if sent_at is not None and channel.readyState == "open":
                    channel.send(json.dumps({
                        "type": "ack",
                        "sent_at": sent_at,
                        "action": action
                    }))

                asyncio.create_task(generate_action_frame(action))

            except Exception as error:
                print("DataChannel message error:", error)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        print("Connection state:", pc.connectionState)

        if pc.connectionState in ("failed", "closed"):
            await pc.close()
            pcs.discard(pc)

    try:
        await pc.setRemoteDescription(
            RTCSessionDescription(
                sdp=params["sdp"],
                type=params["type"]
            )
        )

        pc.addTrack(RobotVideoTrack())

        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        print("WebRTC answer created successfully")

        return web.json_response({
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type
        })

    except Exception:
        await pc.close()
        pcs.discard(pc)
        raise

async def health(request):
    return web.json_response({
        "status": "WorldForge backend running",
        "inference": "DiT + VAE loaded",
        "video": "Action-conditioned frame streaming"
    })

async def on_shutdown(app):
    print("Closing WebRTC connections...")

    await asyncio.gather(
        *(pc.close() for pc in pcs),
        return_exceptions=True
    )

    pcs.clear()
    print("All connections closed")

app = web.Application(middlewares=[cors_middleware])
app.router.add_post("/offer", offer)
app.router.add_get("/health", health)
app.on_shutdown.append(on_shutdown)

if __name__ == "__main__":
    print("-----------------------------------")
    print("Starting WorldForge Action Backend")
    print("-----------------------------------")

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    print("Loading trained DiT and VAE...")
    engine = WorldForgeInference()
    print("Inference engine ready!")

    web.run_app(app, host="127.0.0.1", port=8081)