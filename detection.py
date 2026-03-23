"""
Detection service with hybrid ambulance detection and stability features.

FEATURES:
- Moving average smoothing over last 5 frames
- Frame skip: 1 during emergency, 2 otherwise (optimization)
- Edge detection filtering (removes partial vehicle detections)
- Hybrid ambulance detection with confidence tracking
- Optional multi-camera input layer support

FRAME SKIP LOGIC:
Process every 2nd frame normally for efficiency, but every frame during
emergency for quick ambulance response. Caches results for skipped frames.
No information loss: ambulance tracking is temporal anyway (requires 3+ frames).

PIPELINE:
Frame → [Skip Decision] → YOLO Detection → Edge Filter →
→ Hybrid Ambulance → Lane Aggregation → Smoothing → Return Result
"""
from typing import Any, Dict, List, Optional
from collections import deque
import numpy as np
import logging

from models.vehicle_detection import VehicleDetector, EmergencyVehicleDetector
from utils.traffic_helpers import calculate_lane_density
from ambulance_classifier import HybridAmbulanceDetector
from config import AMBULANCE_USE_CNN, DEBUG_AMBULANCE

logger = logging.getLogger(__name__)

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


# ===== PIPELINE VALIDATION =====
def validate_detection_pipeline(result: Dict[str, Any]) -> bool:
    """
    Validate detection result is consistent and complete.

    Checks:
    - All required keys present
    - Lane counts are integers and non-negative
    - Consistency: if emergency detected, ambulance count > 0
    - Confidence values in valid range [0, 1]

    Args:
        result: Detection result dictionary from DetectionService.detect_vehicles()

    Returns:
        True if validation passes

    Raises:
        AssertionError with descriptive message if validation fails
    """
    required_keys = [
        "result",
        "lane_counts",
        "raw_lane_counts",
        "emergency_detected",
        "emergency_vehicles",
        "ambulance_confidence",
    ]

    # Check all required keys
    assert all(
        key in result for key in required_keys
    ), f"Missing keys in detection result. Has: {list(result.keys())}"

    # Validate lane_counts structure
    assert isinstance(result["lane_counts"], dict), "lane_counts must be dict"
    assert all(
        isinstance(c, int) and c >= 0 for c in result["lane_counts"].values()
    ), "lane counts must be non-negative integers"

    # Validate raw_lane_counts structure
    assert isinstance(result["raw_lane_counts"], dict), "raw_lane_counts must be dict"

    # Validate emergency consistency
    if result["emergency_detected"]:
        assert (
            len(result["emergency_vehicles"]) > 0
        ), "Emergency detected but no vehicles in emergency_vehicles list"
        assert (
            0.0 <= result["ambulance_confidence"] <= 1.0
        ), f"Ambulance confidence out of range: {result['ambulance_confidence']}"

    # Validate confidence is in range
    assert (
        0.0 <= result["ambulance_confidence"] <= 1.0
    ), f"Ambulance confidence out of range: {result['ambulance_confidence']}"

    # Validate vehicle counts are non-negative
    total_count = result.get("total_vehicle_count", 0)
    assert total_count >= 0, f"Total vehicle count negative: {total_count}"

    return True


# ===== MULTI-CAMERA SUPPORT (Optional) =====
def create_detection_service_with_camera_layer(
    camera_mode: str = "single",
    detector: Optional[VehicleDetector] = None,
    emergency_detector: Optional[EmergencyVehicleDetector] = None,
    use_hybrid_ambulance: bool = True,
) -> "DetectionService":
    """
    Factory function to create DetectionService with optional camera layer.

    Args:
        camera_mode: "single" (demo, position-based) or "multi" (production, camera-based)
        detector: Optional custom VehicleDetector
        emergency_detector: Optional custom EmergencyVehicleDetector
        use_hybrid_ambulance: Whether to use hybrid ambulance detection

    Returns:
        Configured DetectionService instance

    Note:
        This is a factory function. Currently it returns a DetectionService that uses
        the legacy position-based lane assignment. In the future, DetectionService
        can be enhanced to support injection of camera input layers.
    """
    service = DetectionService(
        detector=detector,
        emergency_detector=emergency_detector,
        use_hybrid_ambulance=use_hybrid_ambulance,
    )

    if camera_mode.lower() == "multi":
        logger.info("[DetectionService] Multi-camera mode enabled (future enhancement)")
    else:
        logger.info("[DetectionService] Single-camera mode (position-based lane division)")

    return service
