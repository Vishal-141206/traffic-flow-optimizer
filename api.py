"""
Lightweight FastAPI backend for traffic processing and emergency triggering.
Run with: uvicorn api:app --reload
"""
from typing import Dict, Optional

import numpy as np

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "FastAPI is required for api.py. Install with `pip install fastapi uvicorn`."
    ) from exc

from detection import DetectionService
from decision import TrafficDecisionEngine
from controller import TrafficController
from config import LANE_IDS


class ProcessFrameRequest(BaseModel):
    lane_counts: Optional[Dict[str, int]] = None
    trigger_emergency: bool = False


class TriggerEmergencyRequest(BaseModel):
    duration_s: Optional[float] = None


app = FastAPI(title="VisionFlow API", version="1.0.0")

_detection_service = DetectionService()
_controller = TrafficController(TrafficDecisionEngine())
_state: Dict[str, object] = {}
_controller.ensure_state(_state)


@app.post("/process_frame")
def process_frame(req: ProcessFrameRequest):
    # This endpoint supports lane-count mode directly for local simulation.
    if req.lane_counts is not None:
        lane_counts = {lane: int(req.lane_counts.get(lane, 0)) for lane in LANE_IDS}
        _controller.handle_emergency(_state, manual_trigger=req.trigger_emergency, emergency_vehicles=[], frame_width=0)
        network_states = _controller.update_multi_intersection_state(lane_counts, [], 0, _state)
        signal = _controller.control_signals(lane_counts, _state)
        return {
            "lane_counts": lane_counts,
            "movement_counts": signal["movement_counts"],
            "signal_state": signal["signal_state"],
            "current_phase": signal["current_movement"],
            "phase_state": signal["signal_phase"],
            "next_phase": signal["next_phase"],
            "countdown": signal["countdown"],
            "emergency_active": _state.get("emergency_active", False),
            "network_states": network_states,
        }

    # Fallback for required contract: process a blank frame when lane counts are not provided.
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    payload = _detection_service.detect_vehicles(frame)
    lane_counts = payload["lane_counts"]
    _controller.handle_emergency(_state, manual_trigger=req.trigger_emergency, emergency_vehicles=payload["emergency_vehicles"], frame_width=frame.shape[1])
    network_states = _controller.update_multi_intersection_state(lane_counts, payload["emergency_vehicles"], frame.shape[1], _state)
    signal = _controller.control_signals(lane_counts, _state)

    return {
        "lane_counts": lane_counts,
        "movement_counts": signal["movement_counts"],
        "signal_state": signal["signal_state"],
        "current_phase": signal["current_movement"],
        "phase_state": signal["signal_phase"],
        "next_phase": signal["next_phase"],
        "countdown": signal["countdown"],
        "emergency_active": payload["emergency_detected"] or _state.get("emergency_active", False),
        "network_states": network_states,
    }


@app.post("/trigger_emergency")
def trigger_emergency(req: TriggerEmergencyRequest):
    if req.duration_s is not None and req.duration_s <= 0:
        raise HTTPException(status_code=400, detail="duration_s must be > 0")
    _controller.handle_emergency(_state, manual_trigger=True, emergency_vehicles=[], frame_width=0)
    if req.duration_s is not None:
        import time
        _state["emergency_until"] = time.time() + float(req.duration_s)
    return {
        "ok": True,
        "emergency_active": _state.get("emergency_active", False),
        "locked_movement": _state.get("emergency_movement_locked"),
    }
