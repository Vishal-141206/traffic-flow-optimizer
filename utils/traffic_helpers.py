"""
Shared helpers for lane, movement, and emergency route calculations.

CAMERA MODES:
1. SINGLE CAMERA (Demo): One camera view divided into 4 virtual lanes
   - Frame width divided into 4 equal strips
   - Vehicle X-position determines lane

2. MULTI CAMERA (Real): 4 cameras, one per approach direction
   - Each camera feed maps to one lane
   - Counts are aggregated per camera
"""
from typing import Dict, List, Any, Optional

from config import PHASE_GROUPS, PEDESTRIAN_LOW_TRAFFIC_THRESHOLD


# ============ SINGLE CAMERA MODE (Demo) ============
# Divides frame into virtual lanes based on X-position

def calculate_lane_density(vehicles, frame_width: int, num_lanes: int = 4) -> Dict[str, int]:
    """
    Single-camera mode: Divide frame into vertical strips.

    How it works:
    ┌────────┬────────┬────────┬────────┐
    │ Lane 1 │ Lane 2 │ Lane 3 │ Lane 4 │
    │ x<160  │160-320 │320-480 │ x>480  │
    │ NORTH  │  EAST  │ SOUTH  │  WEST  │
    └────────┴────────┴────────┴────────┘

    In real deployment with 4 cameras, use aggregate_multi_camera_counts() instead.
    """
    lane_counts = {f"Lane {idx + 1}": 0 for idx in range(num_lanes)}
    if frame_width <= 0:
        return lane_counts
    lane_width = frame_width / max(1, num_lanes)
    for vehicle in vehicles:
        x_center = vehicle.center[0]
        lane_idx = min(num_lanes - 1, max(0, int(x_center / lane_width)))
        lane_counts[f"Lane {lane_idx + 1}"] += 1
    return lane_counts


# ============ MULTI CAMERA MODE (Real Deployment) ============
# Each camera feeds one direction/lane

def aggregate_multi_camera_counts(camera_counts: Dict[str, int]) -> Dict[str, int]:
    """
    Multi-camera mode: Aggregate counts from 4 separate cameras.

    Usage:
        camera_counts = {
            "cam_north": 5,  # North approach camera detected 5 vehicles
            "cam_east": 3,
            "cam_south": 8,
            "cam_west": 2,
        }
        lane_counts = aggregate_multi_camera_counts(camera_counts)
        # Returns: {"Lane 1": 5, "Lane 2": 3, "Lane 3": 8, "Lane 4": 2}
    """
    # Map camera IDs to lane numbers
    camera_to_lane = {
        "cam_north": "Lane 1",
        "cam_east": "Lane 2",
        "cam_south": "Lane 3",
        "cam_west": "Lane 4",
    }

    lane_counts = {f"Lane {i}": 0 for i in range(1, 5)}
    for cam_id, count in camera_counts.items():
        lane = camera_to_lane.get(cam_id)
        if lane:
            lane_counts[lane] = count

    return lane_counts


def process_single_camera_frame(vehicles, frame_width: int) -> Dict[str, Any]:
    """
    Process a single camera frame (demo mode).
    Returns lane counts and emergency info.
    """
    lane_counts = calculate_lane_density(vehicles, frame_width)
    return {
        "mode": "single_camera",
        "lane_counts": lane_counts,
        "total": sum(lane_counts.values()),
    }


def process_multi_camera_frames(camera_results: Dict[str, List]) -> Dict[str, Any]:
    """
    Process multiple camera frames (real deployment mode).

    Args:
        camera_results: Dict mapping camera_id to list of detected vehicles
            {"cam_north": [vehicle1, vehicle2], "cam_east": [...], ...}

    Returns:
        Aggregated lane counts and info
    """
    camera_counts = {}
    all_vehicles = []
    emergency_vehicles = []

    for cam_id, vehicles in camera_results.items():
        camera_counts[cam_id] = len(vehicles)
        all_vehicles.extend(vehicles)

        # Check for emergency vehicles from any camera
        for v in vehicles:
            if getattr(v, 'is_confirmed_ambulance', False):
                emergency_vehicles.append(v)

    lane_counts = aggregate_multi_camera_counts(camera_counts)

    return {
        "mode": "multi_camera",
        "lane_counts": lane_counts,
        "camera_counts": camera_counts,
        "total": sum(lane_counts.values()),
        "emergency_vehicles": emergency_vehicles,
    }


# ============ COMMON FUNCTIONS (Both Modes) ============


def lane_from_center_x(center_x: int, frame_width: int, num_lanes: int = 4) -> str:
    lane_width = max(1, frame_width // max(1, num_lanes))
    lane_idx = min(num_lanes - 1, max(0, int(center_x / lane_width)))
    return f"Lane {lane_idx + 1}"


def calculate_direction_density(lane_counts: Dict[str, int]) -> Dict[str, int]:
    return {
        "NORTH_SOUTH": lane_counts.get("Lane 1", 0) + lane_counts.get("Lane 3", 0),
        "EAST_WEST": lane_counts.get("Lane 2", 0) + lane_counts.get("Lane 4", 0),
    }


def calculate_movement_counts(lane_counts: Dict[str, int]) -> Dict[str, int]:
    return {
        "NS": lane_counts.get("Lane 1", 0) + lane_counts.get("Lane 3", 0),
        "EW": lane_counts.get("Lane 2", 0) + lane_counts.get("Lane 4", 0),
    }


def lane_to_phase_direction(lane_name: str) -> str:
    if lane_name in PHASE_GROUPS["NORTH_SOUTH"]:
        return "NORTH_SOUTH"
    return "EAST_WEST"


def lane_to_emergency_movement(lane_name: str) -> str:
    if lane_name in PHASE_GROUPS["NORTH_SOUTH"]:
        return "NS"
    return "EW"


def estimate_emergency_direction(center_x: int, frame_width: int) -> str:
    if frame_width <= 0:
        return "STRAIGHT"
    ratio = center_x / frame_width
    if ratio < 0.33:
        return "LEFT"
    if ratio > 0.66:
        return "RIGHT"
    return "STRAIGHT"


def predict_emergency_route(start_intersection: str, direction: str, graph: Dict[str, List[str]]) -> List[str]:
    if start_intersection not in graph:
        return []
    neighbors = graph[start_intersection]
    if not neighbors:
        return [start_intersection]

    if direction == "LEFT":
        first_hop = sorted(neighbors)[0]
    elif direction == "RIGHT":
        first_hop = sorted(neighbors)[-1]
    else:
        first_hop = neighbors[0]

    route = [start_intersection, first_hop]
    prev = start_intersection
    current = first_hop
    for _ in range(2):
        next_candidates = [n for n in graph.get(current, []) if n != prev]
        if not next_candidates:
            break
        nxt = sorted(next_candidates)[0]
        route.append(nxt)
        prev, current = current, nxt

    deduped: List[str] = []
    for node in route:
        if node not in deduped:
            deduped.append(node)
    return deduped


def is_low_traffic(lane_counts: Dict[str, int], threshold: int = PEDESTRIAN_LOW_TRAFFIC_THRESHOLD) -> bool:
    return sum(lane_counts.values()) <= threshold
