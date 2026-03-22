"""
Detection service wrapper around existing YOLO-based detector classes.
"""
from typing import Any, Dict, List, Optional

from models.vehicle_detection import VehicleDetector, EmergencyVehicleDetector
from utils.traffic_helpers import calculate_lane_density


class DetectionService:
    def __init__(self, detector: Optional[VehicleDetector] = None, emergency_detector: Optional[EmergencyVehicleDetector] = None):
        self.detector = detector or VehicleDetector()
        self.emergency_detector = emergency_detector or EmergencyVehicleDetector()

    def detect_vehicles(self, frame) -> Dict[str, Any]:
        result = self.detector.detect(frame, draw_boxes=True)
        emergency_vehicles = self.emergency_detector.detect(frame, result.vehicles)
        lane_counts = calculate_lane_density(result.vehicles, frame.shape[1], num_lanes=4)
        return {
            "result": result,
            "lane_counts": lane_counts,
            "detected_classes": result.vehicle_counts,
            "emergency_detected": len(emergency_vehicles) > 0,
            "emergency_vehicles": emergency_vehicles,
        }
