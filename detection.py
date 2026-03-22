"""
Detection service with hybrid ambulance detection and stability features.

FIXES IMPLEMENTED:
- Moving average smoothing over last 5 frames
- Frame skip: 1 during emergency, 2 otherwise
- Edge detection filtering
- Unstable bbox filtering
"""
from typing import Any, Dict, List, Optional
from collections import deque
import numpy as np

from models.vehicle_detection import VehicleDetector, EmergencyVehicleDetector
from utils.traffic_helpers import calculate_lane_density
from ambulance_classifier import HybridAmbulanceDetector
from config import AMBULANCE_USE_CNN, DEBUG_AMBULANCE

# Smoothing window size
SMOOTHING_WINDOW = 5
# Frame skip during normal operation
FRAME_SKIP_NORMAL = 2
# Frame skip during emergency (process every frame)
FRAME_SKIP_EMERGENCY = 1


class DetectionService:
    """
    Detection service with stability features:
    - Lane count smoothing (moving average)
    - Adaptive frame skip
    - Edge filtering
    """

    def __init__(
        self,
        detector: Optional[VehicleDetector] = None,
        emergency_detector: Optional[EmergencyVehicleDetector] = None,
        use_hybrid_ambulance: bool = True,
    ):
        self.detector = detector or VehicleDetector()
        self.emergency_detector = emergency_detector or EmergencyVehicleDetector()
        self.use_hybrid = use_hybrid_ambulance
        self.hybrid_detector = HybridAmbulanceDetector(use_cnn=AMBULANCE_USE_CNN) if use_hybrid_ambulance else None

        # Smoothing buffers
        self.lane_count_history: Dict[str, deque] = {}
        self.total_count_history: deque = deque(maxlen=SMOOTHING_WINDOW)

        # Frame skip control
        self.frame_count = 0
        self.emergency_active = False
        self.last_processed_result = None

        # Stats
        self.emergency_detections = 0

    def _smooth_counts(self, lane_counts: Dict[str, int]) -> Dict[str, int]:
        """Apply moving average smoothing to lane counts."""
        smoothed = {}
        for lane, count in lane_counts.items():
            if lane not in self.lane_count_history:
                self.lane_count_history[lane] = deque(maxlen=SMOOTHING_WINDOW)
            self.lane_count_history[lane].append(count)

            # Moving average
            history = list(self.lane_count_history[lane])
            smoothed[lane] = int(round(sum(history) / len(history)))

        return smoothed

    def _filter_edge_detections(self, vehicles: List, frame_width: int, margin: int = 20) -> List:
        """Filter out vehicles at frame edges (often partial/unstable)."""
        filtered = []
        for v in vehicles:
            x1, _, x2, _ = v.bbox
            # Keep if not at edges
            if x1 > margin and x2 < frame_width - margin:
                filtered.append(v)
            elif hasattr(v, 'area') and v.area > 5000:
                # Keep large vehicles even at edges
                filtered.append(v)
        return filtered

    def _should_process_frame(self) -> bool:
        """Determine if current frame should be processed based on skip logic."""
        self.frame_count += 1
        skip = FRAME_SKIP_EMERGENCY if self.emergency_active else FRAME_SKIP_NORMAL
        return (self.frame_count % skip) == 0

    def detect_vehicles(self, frame, force_process: bool = False) -> Dict[str, Any]:
        """
        Run detection pipeline with stability features.

        Args:
            frame: BGR image
            force_process: Skip frame skip logic (for manual triggers)

        Returns:
            Detection results dict
        """
        # Frame skip logic
        if not force_process and not self._should_process_frame():
            if self.last_processed_result:
                return self.last_processed_result
            # First frame - must process

        # Stage 1: YOLO detection
        result = self.detector.detect(frame, draw_boxes=True)

        # Filter edge detections
        filtered_vehicles = self._filter_edge_detections(result.vehicles, frame.shape[1])

        # Stage 2+3: Hybrid ambulance detection
        if self.use_hybrid and self.hybrid_detector:
            emergency_vehicles, emergency_detected, emergency_lane, ambulance_confidence = \
                self.hybrid_detector.detect(frame, filtered_vehicles)
        else:
            # Fallback to legacy
            emergency_vehicles = self.emergency_detector.detect(frame, filtered_vehicles)
            emergency_detected = len(emergency_vehicles) > 0
            emergency_lane = None
            ambulance_confidence = 0.5 if emergency_detected else 0.0

            if emergency_detected and emergency_vehicles:
                largest = max(emergency_vehicles, key=lambda v: v.area)
                x_center = largest.center[0]
                lane_width = frame.shape[1] / 4
                lane_idx = int(x_center / lane_width)
                emergency_lane = f"Lane {min(4, lane_idx + 1)}"

        # Calculate lane counts
        lane_counts = calculate_lane_density(filtered_vehicles, frame.shape[1], num_lanes=4)

        # Apply smoothing
        smoothed_counts = self._smooth_counts(lane_counts)

        # Update emergency state for frame skip
        self.emergency_active = emergency_detected

        # Track stats
        if emergency_detected:
            self.emergency_detections += 1

        if DEBUG_AMBULANCE and emergency_detected:
            print(f"[DetectionService] EMERGENCY: {len(emergency_vehicles)} ambulance(s), "
                  f"lane={emergency_lane}, conf={ambulance_confidence:.2f}")

        # Build result
        detection_result = {
            "result": result,
            "lane_counts": smoothed_counts,
            "raw_lane_counts": lane_counts,
            "detected_classes": result.vehicle_counts,
            "emergency_detected": emergency_detected,
            "emergency_vehicles": emergency_vehicles,
            "emergency_lane": emergency_lane,
            "ambulance_confidence": ambulance_confidence,
            "filtered_vehicle_count": len(filtered_vehicles),
            "total_vehicle_count": len(result.vehicles),
        }

        self.last_processed_result = detection_result
        return detection_result

    def reset_tracking(self):
        """Reset all tracking state."""
        if self.hybrid_detector:
            self.hybrid_detector.reset()
        self.lane_count_history.clear()
        self.total_count_history.clear()
        self.emergency_detections = 0
        self.last_processed_result = None

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_frames": self.frame_count,
            "emergency_detections": self.emergency_detections,
            "hybrid_mode": self.use_hybrid,
            "current_frame_skip": FRAME_SKIP_EMERGENCY if self.emergency_active else FRAME_SKIP_NORMAL,
        }


class EnhancedEmergencyDetector:
    """Standalone enhanced emergency detector."""

    def __init__(self, use_cnn: bool = False):
        from ambulance_classifier import AmbulanceClassifier, AMBULANCE_CONFIDENCE_THRESHOLD
        self.classifier = AmbulanceClassifier(use_cnn=use_cnn)
        self.confirm_counters: Dict[int, float] = {}
        self.vehicle_ids: Dict[tuple, int] = {}
        self.next_id = 0
        self.confidence_threshold = AMBULANCE_CONFIDENCE_THRESHOLD

    def _assign_id(self, center: tuple, threshold: int = 50) -> int:
        for prev_center, vid in list(self.vehicle_ids.items()):
            dx = center[0] - prev_center[0]
            dy = center[1] - prev_center[1]
            if (dx * dx + dy * dy) < threshold * threshold:
                del self.vehicle_ids[prev_center]
                self.vehicle_ids[center] = vid
                return vid

        self.next_id += 1
        self.vehicle_ids[center] = self.next_id
        return self.next_id

    def detect(self, frame, vehicles: List, confirm_frames: int = 3) -> List:
        confirmed = []

        for vehicle in vehicles:
            x1, y1, x2, y2 = vehicle.bbox
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            crop = frame[y1:y2, x1:x2]
            vid = self._assign_id(vehicle.center)

            is_amb, confidence, features = self.classifier.is_ambulance(crop, vehicle.bbox, vid)

            if vid not in self.confirm_counters:
                self.confirm_counters[vid] = 0

            if is_amb and confidence >= self.confidence_threshold:
                self.confirm_counters[vid] += 1
            else:
                self.confirm_counters[vid] = max(0, self.confirm_counters[vid] - 0.5)

            if self.confirm_counters[vid] >= confirm_frames:
                vehicle.ambulance_confidence = confidence
                vehicle.ambulance_features = features
                confirmed.append(vehicle)

        # Cleanup
        active_ids = set(self.vehicle_ids.values())
        self.confirm_counters = {k: v for k, v in self.confirm_counters.items() if k in active_ids}

        return confirmed

    def reset(self):
        self.classifier.reset()
        self.confirm_counters.clear()
        self.vehicle_ids.clear()
        self.next_id = 0
