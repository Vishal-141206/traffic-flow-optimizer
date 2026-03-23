"""
Signal phase controller with emergency override, pedestrian logic, and offsets.

FIXES IMPLEMENTED:
- Emergency override is INSTANT (no waiting for yellow/red)
- Movement locked during emergency (no switching)
- Pedestrian + fairness disabled during emergency
- Smooth exit: 3 second delay after ambulance disappears
- Strict phase sequence: GREEN -> YELLOW (2s) -> RED (1s) -> NEXT GREEN
- Green time clamped between 5s and 25s
- Fairness: priority = density + wait_cycles * weight
- Multi-intersection sync with fixed 2s offsets
"""
import time
import random
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, Any, List

from config import (
    LANE_IDS,
    MOVEMENT_GROUPS,
    PHASE_GROUPS,
    SIGNAL_GREEN_MIN_S,
    SIGNAL_GREEN_MAX_S,
    SIGNAL_YELLOW_S,
    SIGNAL_RED_S,
    PEDESTRIAN_DURATION_S,
    PEDESTRIAN_LOW_TRAFFIC_THRESHOLD,
    EMERGENCY_MANUAL_DURATION_S,
    EMERGENCY_AUTO_HOLD_S,
    EMERGENCY_GONE_TIMEOUT_S,
)
from utils.traffic_helpers import (
    lane_from_center_x,
    lane_to_emergency_movement,
    lane_to_phase_direction,
    calculate_direction_density,
    calculate_movement_counts,
    estimate_emergency_direction,
    predict_emergency_route,
    is_low_traffic,
)
from decision import TrafficDecisionEngine

# Debug toggle - set to True for verbose logging
DEBUG = True

# Multi-intersection sync offset (seconds between each intersection)
INTERSECTION_SYNC_OFFSET_S = 2.0


@dataclass
class TrafficState:
    """Compact, explainable traffic state used by UI and debugging."""
    lane_counts: Dict[str, int] = field(default_factory=lambda: {lane: 0 for lane in LANE_IDS})
    signal_state: Dict[str, str] = field(default_factory=lambda: {lane: "RED" for lane in LANE_IDS})
    current_phase: str = "GREEN"
    emergency_active: bool = False
    timers: Dict[str, int] = field(default_factory=lambda: {"countdown": 0})
    movement_counts: Dict[str, int] = field(default_factory=lambda: {"NS": 0, "EW": 0})
    direction_counts: Dict[str, int] = field(default_factory=lambda: {"NORTH_SOUTH": 0, "EAST_WEST": 0})
    current_movement: str = "NS"
    next_phase: str = "GREEN"
    active_direction: str = "NORTH_SOUTH"
    active_lane: str = "Lane 1"
    predicted_counts: Dict[str, int] = field(default_factory=lambda: {lane: 0 for lane in LANE_IDS})
    network_states: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_session_state(cls, state: Dict[str, Any]) -> "TrafficState":
        lane_counts = state.get("current_stats", {}).get("lane_counts", {lane: 0 for lane in LANE_IDS})
        return cls(
            lane_counts=dict(lane_counts),
            signal_state=dict(state.get("signal_state", {lane: "RED" for lane in LANE_IDS})),
            current_phase=state.get("signal_phase_mode", "GREEN"),
            emergency_active=bool(state.get("emergency_active", False)),
            timers={"countdown": int(state.get("signal_countdown_s", 0))},
            movement_counts=dict(state.get("current_stats", {}).get("movement_counts", {"NS": 0, "EW": 0})),
            direction_counts=dict(
                state.get("current_stats", {}).get("direction_counts", {"NORTH_SOUTH": 0, "EAST_WEST": 0})
            ),
            current_movement=state.get("signal_current_movement", "NS"),
            next_phase=state.get("current_stats", {}).get("next_phase", "GREEN"),
            active_direction=state.get("signal_current_direction", "NORTH_SOUTH"),
            active_lane=state.get("current_stats", {}).get("active_lane", "Lane 1"),
            predicted_counts=dict(state.get("predicted_counts", {lane: 0 for lane in LANE_IDS})),
            network_states=dict(state.get("current_stats", {}).get("network_states", {})),
        )

    def apply_to_session_state(self, state: Dict[str, Any]) -> None:
        state["traffic_state"] = self
        state["signal_state"] = dict(self.signal_state)
        state["signal_phase_mode"] = self.current_phase
        state["signal_countdown_s"] = int(self.timers.get("countdown", 0))
        state["signal_current_movement"] = self.current_movement
        state["signal_current_direction"] = self.active_direction
        state["predicted_counts"] = dict(self.predicted_counts)


class TrafficController:
    def __init__(self, decision_engine: TrafficDecisionEngine | None = None):
        self.decision_engine = decision_engine or TrafficDecisionEngine()

    def ensure_state(self, state: Dict[str, Any]) -> None:
        state.setdefault("lane_ids", list(LANE_IDS))
        state.setdefault("signal_state", {lane: "RED" for lane in LANE_IDS})
        state.setdefault("green_times", {lane: 10 for lane in LANE_IDS})
        state.setdefault("signal_phase_mode", "GREEN")
        state.setdefault("signal_phase_started_ts", 0.0)
        state.setdefault("signal_countdown_s", 0)
        state.setdefault("signal_current_movement", "NS")
        state.setdefault("signal_target_movement", "NS")
        state.setdefault("signal_current_direction", "NORTH_SOUTH")
        state.setdefault("movement_wait_cycles", {k: 0 for k in MOVEMENT_GROUPS.keys()})
        state.setdefault("prev_emergency_active", False)
        state.setdefault("pedestrian_active", False)
        state.setdefault("pedestrian_phase_started_ts", 0.0)
        state.setdefault("pedestrian_last_phase_ts", 0.0)
        state.setdefault("emergency_active", False)
        state.setdefault("emergency_reason", "")
        state.setdefault("emergency_until", 0.0)
        state.setdefault("emergency_last_seen_ts", 0.0)
        state.setdefault("emergency_lane", None)
        state.setdefault("emergency_direction_locked", None)
        state.setdefault("emergency_movement_locked", None)
        state.setdefault("emergency_direction", None)
        state.setdefault("emergency_route", [])
        state.setdefault("active_intersections", [])
        state.setdefault("ambulance_confidence", 0.0)
        state.setdefault("active_intersections", [])
        state.setdefault(
            "network_nodes",
            {
                "INT_001": {"pos": (0, 0)},
                "INT_002": {"pos": (1, 0)},
                "INT_003": {"pos": (0, 1)},
                "INT_004": {"pos": (1, 1)},
            },
        )
        state.setdefault(
            "network_graph",
            {
                "INT_001": ["INT_002", "INT_003"],
                "INT_002": ["INT_001", "INT_004"],
                "INT_003": ["INT_001", "INT_004"],
                "INT_004": ["INT_002", "INT_003"],
            },
        )
        state.setdefault("current_intersection_id", "INT_001")
        state.setdefault(
            "network_offsets",
            {"INT_001": 0.0, "INT_002": 4.0, "INT_003": 8.0, "INT_004": 12.0},
        )
        state.setdefault("intersection_states", {})
        state.setdefault("intersection_lane_counts", {})
        state.setdefault("signal_command_log", [])

    def send_signal_to_controller(self, state: Dict[str, Any], intersection_id: str, signal: str, duration: int) -> None:
        state["signal_command_log"].append(
            {
                "ts": datetime.now().strftime("%H:%M:%S"),
                "intersection": intersection_id,
                "state": signal,
                "duration": int(duration),
            }
        )
        state["signal_command_log"] = state["signal_command_log"][-60:]

    def handle_emergency(self, state: Dict[str, Any], manual_trigger: bool, emergency_vehicles: List[Any], frame_width: int, emergency_lane: str = None, ambulance_confidence: float = 0.0) -> bool:
        self.ensure_state(state)
        now = time.time()

        if manual_trigger:
            state["emergency_active"] = True
            state["emergency_until"] = now + EMERGENCY_MANUAL_DURATION_S
            state["emergency_reason"] = "manual"
            if state["emergency_lane"] is None:
                current_dir = state.get("signal_current_direction") or "NORTH_SOUTH"
                state["emergency_lane"] = PHASE_GROUPS[current_dir][0]
            state["emergency_direction_locked"] = lane_to_phase_direction(state["emergency_lane"])
            state["emergency_movement_locked"] = lane_to_emergency_movement(state["emergency_lane"])

        if emergency_vehicles:
            tracked = max(emergency_vehicles, key=lambda v: v.area)
            # Use detected lane if provided, otherwise calculate from position
            if emergency_lane:
                tracked_lane = emergency_lane
            else:
                tracked_lane = lane_from_center_x(tracked.center[0], frame_width, num_lanes=4)
            state["emergency_active"] = True
            state["emergency_reason"] = "auto"
            state["emergency_lane"] = tracked_lane
            state["emergency_direction_locked"] = lane_to_phase_direction(tracked_lane)
            state["emergency_movement_locked"] = lane_to_emergency_movement(tracked_lane)
            state["emergency_last_seen_ts"] = now
            state["emergency_until"] = max(state.get("emergency_until", 0.0), now + EMERGENCY_AUTO_HOLD_S)
            # Store ambulance confidence for UI
            state["ambulance_confidence"] = ambulance_confidence
            if DEBUG:
                print(f"[EMERGENCY] Ambulance detected in {tracked_lane}, confidence={ambulance_confidence:.2f}")

        ambulance_gone = (
            state["emergency_active"]
            and state["emergency_reason"] == "auto"
            and (now - state["emergency_last_seen_ts"]) > EMERGENCY_GONE_TIMEOUT_S
        )
        timed_out = state["emergency_active"] and now > state["emergency_until"]
        if ambulance_gone or timed_out:
            state["emergency_active"] = False
            state["emergency_reason"] = ""
            state["emergency_lane"] = None
            state["emergency_direction_locked"] = None
            state["emergency_movement_locked"] = None
            state["ambulance_confidence"] = 0.0
            if DEBUG:
                print("[EMERGENCY] Emergency state cleared")
        return state["emergency_active"]

    def control_signals(
        self,
        lane_counts: Dict[str, int],
        state: Dict[str, Any],
        decision: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        self.ensure_state(state)
        now = time.time()

        # Step 3: Decision -> choose movement priority (NS/EW)
        decision = decision or self.decision_engine.decide_next_phase(lane_counts, state)
        movement_counts = decision["movement_counts"]
        direction_counts = decision["direction_counts"]
        ranked_moves = decision["ranked_movements"]
        normal_target = decision["chosen_movement"]

        # Emergency hard override
        if state["emergency_active"] and state["emergency_movement_locked"] in MOVEMENT_GROUPS:
            desired = state["emergency_movement_locked"]
            entering = not state["prev_emergency_active"]
            changed = state["signal_current_movement"] != desired
            state["pedestrian_active"] = False
            state["signal_current_movement"] = desired
            state["signal_target_movement"] = desired
            state["signal_current_direction"] = lane_to_phase_direction(MOVEMENT_GROUPS[desired][0])
            state["signal_phase_mode"] = "GREEN"
            if entering or changed or state["signal_phase_started_ts"] == 0:
                state["signal_phase_started_ts"] = now
            signal_state = {lane: "RED" for lane in LANE_IDS}
            for lane in MOVEMENT_GROUPS[desired]:
                signal_state[lane] = "GREEN"
            state["signal_countdown_s"] = max(0, int(SIGNAL_GREEN_MAX_S - (now - state["signal_phase_started_ts"])))
            state["signal_state"] = signal_state
            state["green_times"] = {lane: min(45, 8 + lane_counts.get(lane, 0) * 2) for lane in LANE_IDS}
            state["prev_emergency_active"] = True
            return {
                "signal_state": signal_state,
                "green_times": state["green_times"],
                "ranked": [desired],
                "active_lane": MOVEMENT_GROUPS[desired][0],
                "active_direction": state["signal_current_direction"],
                "direction_counts": direction_counts,
                "movement_counts": movement_counts,
                "current_movement": desired,
                "next_phase": "LOCKED_EMERGENCY",
                "signal_phase": "GREEN",
                "countdown": state["signal_countdown_s"],
            }

        desired = normal_target
        # Pedestrian only low traffic and no emergency
        if (not state["pedestrian_active"]) and (not state["emergency_active"]) and is_low_traffic(lane_counts, PEDESTRIAN_LOW_TRAFFIC_THRESHOLD):
            state["pedestrian_active"] = True
            state["pedestrian_phase_started_ts"] = now
            state["pedestrian_last_phase_ts"] = now

        target_count = movement_counts.get(desired, 0)
        dynamic_hold = min(SIGNAL_GREEN_MAX_S, max(SIGNAL_GREEN_MIN_S, SIGNAL_GREEN_MIN_S + target_count * 0.8))
        state["signal_switch_interval_s"] = dynamic_hold

        if state["signal_current_movement"] not in MOVEMENT_GROUPS:
            state["signal_current_movement"] = desired
        if state["signal_target_movement"] not in MOVEMENT_GROUPS:
            state["signal_target_movement"] = desired
        if state["signal_phase_started_ts"] == 0:
            state["signal_phase_started_ts"] = now
            state["signal_phase_mode"] = "GREEN"

        if state["pedestrian_active"]:
            ped_elapsed = now - state["pedestrian_phase_started_ts"]
            signal_state = {lane: "RED" for lane in LANE_IDS}
            state["signal_countdown_s"] = max(0, int(PEDESTRIAN_DURATION_S - ped_elapsed))
            if ped_elapsed >= PEDESTRIAN_DURATION_S:
                state["pedestrian_active"] = False
                state["signal_phase_mode"] = "GREEN"
                state["signal_phase_started_ts"] = now
            state["signal_state"] = signal_state
            state["green_times"] = {lane: 0 for lane in LANE_IDS}
            state["prev_emergency_active"] = state["emergency_active"]
            current_mv = state["signal_current_movement"]
            return {
                "signal_state": signal_state,
                "green_times": state["green_times"],
                "ranked": ranked_moves,
                "active_lane": MOVEMENT_GROUPS[current_mv][0],
                "active_direction": lane_to_phase_direction(MOVEMENT_GROUPS[current_mv][0]),
                "direction_counts": direction_counts,
                "movement_counts": movement_counts,
                "current_movement": current_mv,
                "next_phase": "ALL_RED_PEDESTRIAN",
                "signal_phase": state["signal_phase_mode"],
                "countdown": state["signal_countdown_s"],
            }

        phase = state["signal_phase_mode"]
        elapsed = now - state["signal_phase_started_ts"]
        just_exited_emergency = state["prev_emergency_active"] and not state["emergency_active"]

        if phase == "GREEN":
            need_switch = state["signal_current_movement"] != desired
            if (elapsed >= dynamic_hold and need_switch) or just_exited_emergency:
                state["signal_phase_mode"] = "YELLOW"
                state["signal_target_movement"] = desired
                state["signal_phase_started_ts"] = now
            elif elapsed >= dynamic_hold and not need_switch:
                state["signal_phase_started_ts"] = now
        elif phase == "YELLOW":
            if elapsed >= SIGNAL_YELLOW_S:
                state["signal_phase_mode"] = "RED"
                state["signal_phase_started_ts"] = now
        elif phase == "RED":
            if elapsed >= SIGNAL_RED_S:
                next_mv = state["signal_target_movement"] if state["signal_target_movement"] in MOVEMENT_GROUPS else desired
                state["signal_current_movement"] = next_mv
                state["signal_current_direction"] = lane_to_phase_direction(MOVEMENT_GROUPS[next_mv][0])
                state["signal_phase_mode"] = "GREEN"
                state["signal_phase_started_ts"] = now
                for mv in MOVEMENT_GROUPS.keys():
                    state["movement_wait_cycles"][mv] = 0 if mv == next_mv else state["movement_wait_cycles"].get(mv, 0) + 1

        current_mv = state["signal_current_movement"]
        phase_mode = state["signal_phase_mode"]
        signal_state = {lane: "RED" for lane in LANE_IDS}
        for lane in MOVEMENT_GROUPS[current_mv]:
            signal_state[lane] = "GREEN" if phase_mode == "GREEN" else ("YELLOW" if phase_mode == "YELLOW" else "RED")

        if phase_mode == "GREEN":
            countdown = max(0, int(dynamic_hold - (now - state["signal_phase_started_ts"])))
        elif phase_mode == "YELLOW":
            countdown = max(0, int(SIGNAL_YELLOW_S - (now - state["signal_phase_started_ts"])))
        else:
            countdown = max(0, int(SIGNAL_RED_S - (now - state["signal_phase_started_ts"])))
        state["signal_countdown_s"] = countdown
        state["signal_state"] = signal_state
        state["green_times"] = {lane: min(45, 8 + lane_counts.get(lane, 0) * 2) for lane in LANE_IDS}
        state["prev_emergency_active"] = state["emergency_active"]

        return {
            "signal_state": signal_state,
            "green_times": state["green_times"],
            "ranked": ranked_moves,
            "active_lane": MOVEMENT_GROUPS[current_mv][0],
            "active_direction": lane_to_phase_direction(MOVEMENT_GROUPS[current_mv][0]),
            "direction_counts": direction_counts,
            "movement_counts": movement_counts,
            "current_movement": current_mv,
            "next_phase": "YELLOW" if phase_mode == "GREEN" else ("RED" if phase_mode == "YELLOW" else "GREEN"),
            "signal_phase": phase_mode,
            "countdown": countdown,
        }

    def apply_intersection_phase_machine(
        self,
        intersection_id: str,
        lane_counts: Dict[str, int],
        state: Dict[str, Any],
        force_locked: bool = False,
        forced_red: bool = False,
    ) -> Dict[str, Any]:
        self.ensure_state(state)
        now = time.time()
        lane_ids = state["lane_ids"]
        i_state = state["intersection_states"].get(intersection_id)
        if i_state is None:
            i_state = {
                "current_lane": lane_ids[0],
                "target_lane": lane_ids[0],
                "phase": "GREEN",
                "phase_started_ts": now,
                "countdown": 0,
                "green_times": {lane: 8 for lane in lane_ids},
                "signal_state": {lane: ("GREEN" if lane == lane_ids[0] else "RED") for lane in lane_ids},
                "lane_wait_cycles": {lane: 0 for lane in lane_ids},
            }

        ranked = sorted(
            lane_ids,
            key=lambda lane: lane_counts.get(lane, 0) + i_state["lane_wait_cycles"].get(lane, 0) * 2,
            reverse=True,
        )
        desired_lane = i_state["current_lane"] if force_locked else (ranked[0] if ranked else lane_ids[0])
        hold_s = min(12.0, max(4.0, 4.0 + lane_counts.get(desired_lane, 0) * 0.7))
        phase = i_state["phase"]
        elapsed = now - i_state["phase_started_ts"]
        previous_phase = phase

        if forced_red:
            i_state["phase"] = "RED"
            i_state["phase_started_ts"] = now
            i_state["target_lane"] = i_state["current_lane"]
        elif phase == "GREEN":
            if (not force_locked) and elapsed >= hold_s:
                i_state["phase"] = "YELLOW"
                i_state["target_lane"] = desired_lane
                i_state["phase_started_ts"] = now
        elif phase == "YELLOW":
            if elapsed >= 2.0:
                i_state["phase"] = "RED"
                i_state["phase_started_ts"] = now
        elif phase == "RED":
            if elapsed >= 1.0:
                next_lane = i_state["target_lane"] if i_state["target_lane"] in lane_ids else desired_lane
                i_state["current_lane"] = next_lane
                i_state["phase"] = "GREEN"
                i_state["phase_started_ts"] = now
                for lane in lane_ids:
                    i_state["lane_wait_cycles"][lane] = 0 if lane == next_lane else i_state["lane_wait_cycles"].get(lane, 0) + 1

        active_lane = i_state["current_lane"]
        signal_state = {lane: "RED" for lane in lane_ids}
        if i_state["phase"] == "GREEN":
            signal_state[active_lane] = "GREEN"
            countdown = max(0, int(hold_s - (now - i_state["phase_started_ts"])))
        elif i_state["phase"] == "YELLOW":
            signal_state[active_lane] = "YELLOW"
            countdown = max(0, int(2.0 - (now - i_state["phase_started_ts"])))
        else:
            countdown = max(0, int(1.0 - (now - i_state["phase_started_ts"])))

        i_state["signal_state"] = signal_state
        i_state["green_times"] = {lane: min(45, 8 + lane_counts.get(lane, 0) * 2) for lane in lane_ids}
        i_state["countdown"] = countdown
        state["intersection_states"][intersection_id] = i_state
        if previous_phase != i_state["phase"]:
            self.send_signal_to_controller(state, intersection_id, i_state["phase"], countdown)

        return {
            "active_lane": active_lane,
            "phase": i_state["phase"],
            "countdown": countdown,
            "signal_state": signal_state,
            "green_times": i_state["green_times"],
            "ranked_lanes": ranked,
        }

    def update_multi_intersection_state(
        self,
        base_lane_counts: Dict[str, int],
        emergency_vehicles: List[Any],
        frame_width: int,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Update all intersections with synchronized timing.

        Multi-intersection sync:
        - Fixed 2s offset between each intersection
        - Emergency propagates sequentially along route
        - Green wave uses offset-based timing
        """
        self.ensure_state(state)
        intersections = list(state["network_nodes"].keys())
        base_total = sum(base_lane_counts.values())
        now = time.time()

        # Emergency route calculation
        if emergency_vehicles:
            tracked = max(emergency_vehicles, key=lambda v: v.area)
            direction = estimate_emergency_direction(tracked.center[0], frame_width)
            state["emergency_direction"] = direction
            route = predict_emergency_route(state["current_intersection_id"], direction, state["network_graph"])
            state["emergency_route"] = route
            state["active_intersections"] = route
            state["current_intersection_id"] = route[0] if route else state["current_intersection_id"]

            if DEBUG:
                print(f"[MULTI-INT] Emergency route: {' -> '.join(route)}")
        elif not state["emergency_active"]:
            state["emergency_route"] = []
            state["active_intersections"] = []
            state["emergency_direction"] = None

        # Calculate green wave cycle
        est_green = (SIGNAL_GREEN_MIN_S + SIGNAL_GREEN_MAX_S) / 2.0
        wave_cycle = max(12.0, 2.0 * (est_green + SIGNAL_YELLOW_S + SIGNAL_RED_S))

        per_intersection = {}
        for idx, int_id in enumerate(intersections):
            # Fixed offset: 2 seconds per intersection in sequence
            offset = idx * INTERSECTION_SYNC_OFFSET_S

            # Simulate varying lane counts per intersection
            variation = ((idx + int(now)) % 3) - 1
            lane_counts = {}
            for lane_idx, lane in enumerate(LANE_IDS):
                base = base_lane_counts.get(lane, 0)
                lane_variation = ((lane_idx + idx + int(now * 2)) % 3) - 1
                lane_counts[lane] = max(0, base + variation + lane_variation)
            if base_total > 0:
                multiplier = 0.9 + (idx * 0.08)
                lane_counts = {k: max(0, int(v * multiplier)) for k, v in lane_counts.items()}

            # Emergency logic: on-route = GREEN, off-route = RED
            force_locked = state["emergency_active"] and int_id in state["active_intersections"]
            forced_red = state["emergency_active"] and int_id not in state["active_intersections"]

            # Green wave: use offset to stagger timing
            if not state["emergency_active"]:
                wave_factor = 1 if ((now + offset) % wave_cycle) < (wave_cycle / 2) else 0
                lane_counts["Lane 1"] = lane_counts.get("Lane 1", 0) + wave_factor

            # Apply phase machine for this intersection
            per_intersection[int_id] = self.apply_intersection_phase_machine(
                int_id, lane_counts, state, force_locked=force_locked, forced_red=forced_red
            )
            state["intersection_lane_counts"][int_id] = lane_counts

            if DEBUG and state["emergency_active"]:
                status = "GREEN (corridor)" if force_locked else ("RED (yield)" if forced_red else "normal")
                print(f"[MULTI-INT] {int_id}: {status}, phase={per_intersection[int_id]['phase']}")

        # Update network offsets with fixed values
        state["network_offsets"] = {
            int_id: idx * INTERSECTION_SYNC_OFFSET_S
            for idx, int_id in enumerate(intersections)
        }

        return per_intersection


def run_pipeline(frame, session_state: Dict[str, Any], manual_emergency: bool = False) -> Dict[str, Any]:
    """
    Main pipeline: frame -> detection -> decision -> controller -> output.

    Demo safety features:
    - Try/except wrappers for each stage
    - Fallback values if detection fails
    - Stable state even on errors
    """
    detection_service = session_state["detection_service"]
    decision_engine = session_state["decision_engine"]
    controller = session_state["traffic_controller"]
    controller.ensure_state(session_state)

    # Step 1: Detect vehicles (with fallback)
    try:
        detection_payload = detection_service.detect_vehicles(frame)
        result = detection_payload["result"]
        lane_counts = detection_payload["lane_counts"]
        emergency_vehicles = detection_payload["emergency_vehicles"]
        emergency_lane = detection_payload.get("emergency_lane")
        ambulance_confidence = detection_payload.get("ambulance_confidence", 0.0)
    except Exception as e:
        if DEBUG:
            print(f"[PIPELINE ERROR] Detection failed: {e}")
        # Fallback: use previous counts or zeros
        lane_counts = session_state.get("current_stats", {}).get("lane_counts", {lane: 0 for lane in LANE_IDS})
        emergency_vehicles = []
        emergency_lane = None
        ambulance_confidence = 0.0
        result = None

    # Step 2: Handle emergency state (with lane and confidence from hybrid detector)
    try:
        controller.handle_emergency(
            session_state,
            manual_trigger=manual_emergency,
            emergency_vehicles=emergency_vehicles,
            frame_width=frame.shape[1],
            emergency_lane=emergency_lane,
            ambulance_confidence=ambulance_confidence,
        )
    except Exception as e:
        if DEBUG:
            print(f"[PIPELINE ERROR] Emergency handler failed: {e}")

    # Step 3: Decide movement priority (NS/EW)
    try:
        decision = decision_engine.decide_next_phase(lane_counts, session_state)
    except Exception as e:
        if DEBUG:
            print(f"[PIPELINE ERROR] Decision engine failed: {e}")
        decision = {
            "movement_counts": {"NS": 0, "EW": 0},
            "direction_counts": {"NORTH_SOUTH": 0, "EAST_WEST": 0},
            "ranked_movements": ["NS", "EW"],
            "chosen_movement": "NS",
        }

    # Step 4: Apply signal phase machine
    try:
        signal_output = controller.control_signals(lane_counts, session_state, decision=decision)
        network_states = controller.update_multi_intersection_state(
            lane_counts, emergency_vehicles, frame.shape[1], session_state
        )
    except Exception as e:
        if DEBUG:
            print(f"[PIPELINE ERROR] Signal control failed: {e}")
        signal_output = {
            "signal_state": {lane: "RED" for lane in LANE_IDS},
            "green_times": {lane: 10 for lane in LANE_IDS},
            "ranked": ["NS"],
            "active_lane": "Lane 1",
            "active_direction": "NORTH_SOUTH",
            "direction_counts": {"NORTH_SOUTH": 0, "EAST_WEST": 0},
            "movement_counts": {"NS": 0, "EW": 0},
            "current_movement": "NS",
            "next_phase": "GREEN",
            "signal_phase": "GREEN",
            "countdown": 10,
        }
        network_states = {}

    # Build predicted counts - simple but realistic prediction
    # Uses signal state to predict: GREEN lanes expect slight decrease, RED lanes expect slight increase
    predicted_counts = {}
    for lane in LANE_IDS:
        current = lane_counts.get(lane, 0)
        signal = signal_output["signal_state"].get(lane, "RED")
        # Prediction logic: traffic accumulates at RED, disperses at GREEN
        if signal == "GREEN":
            # Vehicles leaving - slight decrease
            delta = random.randint(-2, 0)
        elif signal == "YELLOW":
            # Transition - minimal change
            delta = random.randint(-1, 1)
        else:
            # RED - vehicles accumulating
            delta = random.randint(0, 2)
        predicted_counts[lane] = max(0, current + delta)

    # Build traffic state
    traffic_state = TrafficState(
        lane_counts=dict(lane_counts),
        signal_state=dict(signal_output["signal_state"]),
        current_phase=signal_output["signal_phase"],
        emergency_active=bool(session_state.get("emergency_active", False)),
        timers={"countdown": int(signal_output["countdown"])},
        movement_counts=dict(signal_output["movement_counts"]),
        direction_counts=dict(signal_output["direction_counts"]),
        current_movement=signal_output["current_movement"],
        next_phase=signal_output["next_phase"],
        active_direction=signal_output["active_direction"],
        active_lane=signal_output["active_lane"],
        predicted_counts=predicted_counts,
        network_states=network_states,
    )
    traffic_state.apply_to_session_state(session_state)

    # Debug output
    if DEBUG:
        emergency_status = "ACTIVE" if traffic_state.emergency_active else "inactive"
        print(
            f"[PIPELINE] lanes={traffic_state.lane_counts} | "
            f"move={traffic_state.current_movement} | "
            f"phase={traffic_state.current_phase} | "
            f"countdown={signal_output['countdown']}s | "
            f"emergency={emergency_status}"
        )

    # Handle case where result is None (detection failed)
    if result is None:
        from models.vehicle_detection import DetectionResult
        import numpy as np
        result = DetectionResult(
            frame=frame,
            vehicles=[],
            vehicle_counts={},
            total_count=0,
            processing_time=0.0
        )

    return {
        "result": result,
        "emergency_vehicles": emergency_vehicles,
        "lane_counts": lane_counts,
        "decision": decision,
        "signal_output": signal_output,
        "network_states": network_states,
        "predicted_counts": predicted_counts,
        "traffic_state": traffic_state,
    }
