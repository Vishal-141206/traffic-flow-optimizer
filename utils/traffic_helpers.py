"""
Shared helpers for lane, movement, and emergency route calculations.
"""
from typing import Dict, List

from config import PHASE_GROUPS, PEDESTRIAN_LOW_TRAFFIC_THRESHOLD


def calculate_lane_density(vehicles, frame_width: int, num_lanes: int = 4) -> Dict[str, int]:
    lane_counts = {f"Lane {idx + 1}": 0 for idx in range(num_lanes)}
    if frame_width <= 0:
        return lane_counts
    lane_width = frame_width / max(1, num_lanes)
    for vehicle in vehicles:
        x_center = vehicle.center[0]
        lane_idx = min(num_lanes - 1, max(0, int(x_center / lane_width)))
        lane_counts[f"Lane {lane_idx + 1}"] += 1
    return lane_counts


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
