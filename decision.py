"""
Traffic decision engine: lane counts -> movement choice with fairness.
"""
from typing import Dict, Any

from config import MOVEMENT_GROUPS
from utils.traffic_helpers import calculate_direction_density, calculate_movement_counts


class TrafficDecisionEngine:
    def __init__(self, fairness_weight: int = 2):
        self.fairness_weight = fairness_weight

    def decide_next_phase(self, lane_counts: Dict[str, int], state: Dict[str, Any]) -> Dict[str, Any]:
        movement_counts = calculate_movement_counts(lane_counts)
        direction_counts = calculate_direction_density(lane_counts)
        wait_cycles = state.get("movement_wait_cycles", {k: 0 for k in MOVEMENT_GROUPS.keys()})

        scores = {
            mv: movement_counts.get(mv, 0) + wait_cycles.get(mv, 0) * self.fairness_weight
            for mv in MOVEMENT_GROUPS.keys()
        }
        ranked = sorted(scores.keys(), key=lambda mv: scores[mv], reverse=True)
        chosen = ranked[0] if ranked else "NS"
        return {
            "movement_counts": movement_counts,
            "direction_counts": direction_counts,
            "ranked_movements": ranked,
            "chosen_movement": chosen,
            "scores": scores,
        }
