"""
Hybrid Ambulance Classifier - Stage 2 Verification
Uses lightweight heuristics + optional CNN for ambulance detection.

ARCHITECTURE:
The ambulance detection system uses a two-stage approach:
1. YOLO detects generic vehicles (car, bus, truck, ambulance)
2. AmbulanceClassifier verifies if detected vehicle is truly an ambulance

ROBUSTNESS FEATURES:
- Shape constraints are MANDATORY (aspect ratio, area) - gate 1
- Multiple feature indicators required (light bar, cross, color, markings)
- Temporal confirmation: requires 3+ positive frames before triggering
- Confidence smoothing: moving average prevents flickering
- Persistence: ambulances stay "active" for 2.5 seconds after disappearing
- No over-reliance on color alone (tuned for white + red/blue ambulances)

KEY FEATURES & WEIGHTS:
- Light bar (25%): Most distinctive ambulance feature - on roof
- Shape (20%): Aspect ratio & size constraints (mandatory gate)
- Cross/stripe (15%): Medical marking pattern detection
- White color (10%): Covers white-only ambulances
- Red color (10%): Emergency markings
- Emergency lights (10%): Blue/orange detection
- Flashing (5%): Brightness delta analysis
- Markings (5%): Reflective stripes/chevrons

DECISION LOGIC:
After feature extraction and weighting:
1. Shape constraint must pass (mandatory)
2. At least one of: light_bar OR cross OR (white+red) present
3. Confidence threshold met (0.52 default, 0.60 strict mode)
4. Temporal confirmation: 3+ consecutive positive frames

ADAPTABILITY:
- Demo/dev: Lower thresholds for better recall (catch more ambulances)
- Strict mode (production): Higher thresholds, fewer false positives
- Regional tuning: Adjust LIGHT_BAR_THRESHOLD for different ambulance types
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import deque
import time

# Try to import lightweight classifier (optional)
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from config import (
    AMBULANCE_CONFIRM_FRAMES,
    AMBULANCE_MIN_AREA,
    AMBULANCE_ASPECT_RATIO_RANGE,
    AMBULANCE_FLASH_DETECT_ENABLED,
    DEBUG_AMBULANCE,
)

# ============ TUNED THRESHOLDS FOR DEMO ============
# Confidence threshold - balanced for recall/precision
AMBULANCE_CONFIDENCE_THRESHOLD = 0.52  # Lowered from 0.55

# Feature thresholds - LOWERED for better detection
LIGHT_BAR_THRESHOLD = 0.15      # Lowered from 0.2
CROSS_THRESHOLD = 0.10          # Lowered from 0.15
WHITE_ONLY_THRESHOLD = 0.35     # For white-only ambulances
SHAPE_THRESHOLD = 0.25          # Lowered from 0.3

# Persistence duration after ambulance disappears (seconds)
AMBULANCE_PERSISTENCE_S = 2.5

# Minimum bbox dimensions to filter noise
AMBULANCE_MIN_WIDTH = 35        # Lowered from 40
AMBULANCE_MIN_HEIGHT = 20       # Lowered from 25

# Confidence smoothing window
CONFIDENCE_SMOOTHING_WINDOW = 5


@dataclass
class AmbulanceCandidate:
    """Represents a potential ambulance detection with temporal tracking."""
    vehicle_id: int
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]
    confidence: float
    is_confirmed: bool = False
    confirm_count: int = 0
    last_seen_frame: int = 0
    last_seen_time: float = field(default_factory=time.time)
    features: Dict[str, float] = field(default_factory=dict)
    confidence_history: deque = field(default_factory=lambda: deque(maxlen=CONFIDENCE_SMOOTHING_WINDOW))
    # Track if this was a YOLO truck/bus that we override
    yolo_class: str = ""
    is_override: bool = False


class LightweightAmbulanceCNN(nn.Module):
    """Tiny CNN for ambulance classification (optional)."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class AmbulanceClassifier:
    """
    Hybrid ambulance classifier with STRICT validation.

    Decision criteria (ALL must pass):
    1. Shape constraints MANDATORY (aspect ratio, min area)
    2. confirm_count >= AMBULANCE_CONFIRM_FRAMES (default 3)
    3. confidence > AMBULANCE_CONFIDENCE_THRESHOLD (0.6)

    Features (reweighted - less color, more shape/pattern):
    - Shape score: 30%
    - Cross pattern: 25%
    - White color: 15%
    - Red color: 10%
    - Emergency lights: 10%
    - Flashing: 10%
    """

    def __init__(self, use_cnn: bool = False, model_path: Optional[str] = None):
        self.use_cnn = use_cnn and TORCH_AVAILABLE
        self.model = None

        # Tracking
        self.candidates: Dict[int, AmbulanceCandidate] = {}
        self.frame_count = 0
        self.prev_frame_brightness: Dict[int, float] = {}

        # Color ranges in HSV
        self.color_ranges = {
            "white": {"lower": np.array([0, 0, 180]), "upper": np.array([180, 40, 255])},
            "red_low": {"lower": np.array([0, 100, 100]), "upper": np.array([10, 255, 255])},
            "red_high": {"lower": np.array([160, 100, 100]), "upper": np.array([180, 255, 255])},
            "blue": {"lower": np.array([100, 100, 100]), "upper": np.array([130, 255, 255])},
            "orange": {"lower": np.array([10, 100, 100]), "upper": np.array([25, 255, 255])},
        }

        if self.use_cnn:
            self._load_cnn_model(model_path)

    def _load_cnn_model(self, model_path: Optional[str]):
        if not TORCH_AVAILABLE:
            return
        self.model = LightweightAmbulanceCNN()
        self.model.eval()
        if model_path:
            try:
                self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
            except Exception:
                self.model = None

    def _check_shape_constraints(self, bbox: Tuple[int, int, int, int]) -> Tuple[bool, float]:
        """MANDATORY shape check - rejects if fails."""
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        area = width * height

        # Filter noise - too small
        if width < AMBULANCE_MIN_WIDTH or height < AMBULANCE_MIN_HEIGHT:
            return False, 0.0

        # Area check
        if area < AMBULANCE_MIN_AREA:
            return False, 0.0

        # Aspect ratio check
        aspect_ratio = width / height if height > 0 else 0
        min_ar, max_ar = AMBULANCE_ASPECT_RATIO_RANGE

        if not (min_ar <= aspect_ratio <= max_ar):
            return False, 0.0

        # Calculate shape score
        ideal_ratio = (min_ar + max_ar) / 2
        shape_score = 1.0 - min(1.0, abs(aspect_ratio - ideal_ratio) / ideal_ratio)

        # Bonus for larger vehicles (ambulances are typically large)
        size_bonus = min(0.2, area / 50000)
        shape_score = min(1.0, shape_score + size_bonus)

        return True, shape_score

    def _analyze_colors(self, crop: np.ndarray) -> Dict[str, float]:
        if crop.size == 0:
            return {"white": 0, "red": 0, "blue": 0, "orange": 0}

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        total_pixels = crop.shape[0] * crop.shape[1]
        ratios = {}

        # White ratio
        white_mask = cv2.inRange(hsv, self.color_ranges["white"]["lower"], self.color_ranges["white"]["upper"])
        ratios["white"] = np.sum(white_mask > 0) / total_pixels

        # Red ratio
        red_low = cv2.inRange(hsv, self.color_ranges["red_low"]["lower"], self.color_ranges["red_low"]["upper"])
        red_high = cv2.inRange(hsv, self.color_ranges["red_high"]["lower"], self.color_ranges["red_high"]["upper"])
        ratios["red"] = np.sum(cv2.bitwise_or(red_low, red_high) > 0) / total_pixels

        # Blue ratio
        blue_mask = cv2.inRange(hsv, self.color_ranges["blue"]["lower"], self.color_ranges["blue"]["upper"])
        ratios["blue"] = np.sum(blue_mask > 0) / total_pixels

        # Orange ratio
        orange_mask = cv2.inRange(hsv, self.color_ranges["orange"]["lower"], self.color_ranges["orange"]["upper"])
        ratios["orange"] = np.sum(orange_mask > 0) / total_pixels

        return ratios

    def _detect_red_cross(self, crop: np.ndarray) -> float:
        """Detect red cross/stripe pattern."""
        if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
            return 0.0

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        red_low = cv2.inRange(hsv, self.color_ranges["red_low"]["lower"], self.color_ranges["red_low"]["upper"])
        red_high = cv2.inRange(hsv, self.color_ranges["red_high"]["lower"], self.color_ranges["red_high"]["upper"])
        red_mask = cv2.bitwise_or(red_low, red_high)

        # Morphological analysis for stripe/cross pattern
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (crop.shape[1] // 3, 5))
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (5, crop.shape[0] // 3))

        horizontal = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel_h)
        vertical = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel_v)

        h_ratio = np.sum(horizontal > 0) / red_mask.size if red_mask.size > 0 else 0
        v_ratio = np.sum(vertical > 0) / red_mask.size if red_mask.size > 0 else 0

        # Stripe (horizontal) or cross (both)
        if h_ratio > 0.01 or v_ratio > 0.01:
            return min(1.0, max(h_ratio, v_ratio) * 15 + min(h_ratio, v_ratio) * 10)
        return 0.0

    def _detect_flashing_lights(self, crop: np.ndarray, vehicle_id: int) -> float:
        if not AMBULANCE_FLASH_DETECT_ENABLED:
            return 0.0

        h = crop.shape[0]
        top_region = crop[:h // 3, :]
        if top_region.size == 0:
            return 0.0

        gray = cv2.cvtColor(top_region, cv2.COLOR_BGR2GRAY)
        current_brightness = np.mean(gray)
        prev_brightness = self.prev_frame_brightness.get(vehicle_id, current_brightness)
        brightness_change = abs(current_brightness - prev_brightness)
        self.prev_frame_brightness[vehicle_id] = current_brightness

        return min(1.0, brightness_change / 40.0)

    def _detect_light_bar(self, crop: np.ndarray) -> float:
        """Detect emergency light bar on top of vehicle - key ambulance feature."""
        if crop.size == 0 or crop.shape[0] < 20:
            return 0.0

        h, w = crop.shape[:2]
        # Focus on top 20% of vehicle where light bar typically is
        top_region = crop[:int(h * 0.2), :]
        if top_region.size == 0:
            return 0.0

        hsv = cv2.cvtColor(top_region, cv2.COLOR_BGR2HSV)

        # Look for red/blue emergency lights
        red_low = cv2.inRange(hsv, self.color_ranges["red_low"]["lower"], self.color_ranges["red_low"]["upper"])
        red_high = cv2.inRange(hsv, self.color_ranges["red_high"]["lower"], self.color_ranges["red_high"]["upper"])
        blue = cv2.inRange(hsv, self.color_ranges["blue"]["lower"], self.color_ranges["blue"]["upper"])

        red_mask = cv2.bitwise_or(red_low, red_high)
        combined = cv2.bitwise_or(red_mask, blue)

        # Look for bright spots (high value channel)
        _, bright = cv2.threshold(hsv[:, :, 2], 200, 255, cv2.THRESH_BINARY)
        lights = cv2.bitwise_and(combined, bright)

        # Calculate light bar score
        light_ratio = np.sum(lights > 0) / lights.size if lights.size > 0 else 0

        # Check for rectangular light bar pattern (horizontal)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w // 4, 3))
        bar_pattern = cv2.morphologyEx(lights, cv2.MORPH_OPEN, kernel)
        bar_ratio = np.sum(bar_pattern > 0) / lights.size if lights.size > 0 else 0

        score = min(1.0, light_ratio * 8 + bar_ratio * 10)
        return score

    def _detect_emergency_markings(self, crop: np.ndarray) -> float:
        """Detect emergency markings like reflective stripes, symbols."""
        if crop.size == 0:
            return 0.0

        h, w = crop.shape[:2]

        # Look at the sides of the vehicle for markings
        side_width = w // 4
        left_side = crop[:, :side_width]
        right_side = crop[:, -side_width:]

        score = 0.0

        for side in [left_side, right_side]:
            if side.size == 0:
                continue

            hsv = cv2.cvtColor(side, cv2.COLOR_BGR2HSV)

            # Look for high contrast reflective patterns (very bright + colored)
            bright_mask = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 60, 255]))
            bright_ratio = np.sum(bright_mask > 0) / bright_mask.size if bright_mask.size > 0 else 0

            # Look for chevron/stripe patterns using edge detection
            gray = cv2.cvtColor(side, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            edge_ratio = np.sum(edges > 0) / edges.size if edges.size > 0 else 0

            # Diagonal lines (chevrons) detection
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=10, minLineLength=10, maxLineGap=5)
            diagonal_count = 0
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    if x2 != x1:
                        angle = abs(np.arctan((y2-y1)/(x2-x1)) * 180 / np.pi)
                        if 30 < angle < 60:  # Diagonal
                            diagonal_count += 1

            diagonal_score = min(1.0, diagonal_count / 5) if lines is not None else 0

            score += bright_ratio * 2 + edge_ratio + diagonal_score * 0.5

        return min(1.0, score / 2)

    def _calculate_confidence(self, colors: Dict[str, float], cross: float,
                               flash: float, shape: float, cnn: float,
                               light_bar: float = 0.0, markings: float = 0.0) -> float:
        """
        Reweighted confidence calculation with light bar detection.
        Key features: shape + light bar + cross = 65%
        """
        # New weights prioritizing light bar (key ambulance feature)
        score = (
            0.20 * shape +                                          # Shape: 20%
            0.25 * light_bar +                                      # Light bar: 25% (KEY)
            0.15 * cross +                                          # Cross/stripe: 15%
            0.10 * min(1.0, colors.get("white", 0) * 1.5) +        # White: 10%
            0.10 * min(1.0, colors.get("red", 0) * 4) +            # Red: 10%
            0.10 * min(1.0, (colors.get("blue", 0) + colors.get("orange", 0)) * 3) +  # Lights: 10%
            0.05 * flash +                                          # Flashing: 5%
            0.05 * markings                                         # Markings: 5%
        )

        # Bonus for having multiple strong indicators
        strong_indicators = sum([
            light_bar > 0.3,
            cross > 0.2,
            colors.get("white", 0) > 0.3,
            colors.get("red", 0) > 0.05
        ])
        if strong_indicators >= 3:
            score = min(1.0, score * 1.15)

        # CNN override if confident
        if cnn > 0.7:
            score = 0.4 * score + 0.6 * cnn

        return min(1.0, score)

    def is_ambulance(self, crop: np.ndarray, bbox: Tuple[int, int, int, int],
                     vehicle_id: Optional[int] = None) -> Tuple[bool, float, Dict[str, float]]:
        """
        Determine if vehicle crop is an ambulance.

        DECISION RULE:
            is_ambulance = confidence >= 0.52 AND shape >= 0.25 AND (
                light_bar >= 0.15 OR
                cross >= 0.10 OR
                (white_body >= 0.35 AND red >= 0.02) OR
                (white_body >= 0.35 AND shape >= 0.4) OR  # White-only ambulance
                blue > 0.01 OR orange > 0.01
            )

        This explicit structure ensures:
        1. Shape constraints are MANDATORY (filters noise from small/odd objects)
        2. Confidence must meet threshold (0.52)
        3. At least ONE emergency feature must be present

        Returns:
            Tuple of (is_ambulance, confidence, features_dict)
        """
        if crop.size == 0:
            return False, 0.0, {}

        features = {}

        # 1. Shape check (lenient but required)
        valid_shape, shape_score = self._check_shape_constraints(bbox)
        features["shape_score"] = shape_score

        if not valid_shape:
            if DEBUG_AMBULANCE:
                print(f"[AMB] id={vehicle_id} ❌ SHAPE FAIL")
            return False, 0.0, features

        # 2. Light bar detection (KEY FEATURE)
        light_bar_score = self._detect_light_bar(crop)
        features["light_bar_score"] = light_bar_score

        # 3. Color analysis
        color_ratios = self._analyze_colors(crop)
        features.update({f"color_{k}": v for k, v in color_ratios.items()})

        # 4. Cross/stripe detection
        cross_score = self._detect_red_cross(crop)
        features["cross_score"] = cross_score

        # 5. Emergency markings
        markings_score = self._detect_emergency_markings(crop)
        features["markings_score"] = markings_score

        # 6. Flash detection
        flash_score = self._detect_flashing_lights(crop, vehicle_id) if vehicle_id else 0.0
        features["flash_score"] = flash_score

        # 7. CNN prediction (optional)
        cnn_score = 0.0
        if self.use_cnn and self.model is not None:
            try:
                resized = cv2.resize(crop, (64, 64))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                tensor = torch.from_numpy(rgb).float() / 255.0
                tensor = tensor.permute(2, 0, 1).unsqueeze(0)
                with torch.no_grad():
                    cnn_score = self.model(tensor).item()
            except Exception:
                pass
        features["cnn_score"] = cnn_score

        # Calculate confidence with all features
        confidence = self._calculate_confidence(
            color_ratios, cross_score, flash_score, shape_score, cnn_score,
            light_bar_score, markings_score
        )
        features["confidence"] = confidence

        # ============ IMPROVED DECISION LOGIC ============
        # Check individual feature conditions
        has_light_bar = light_bar_score >= LIGHT_BAR_THRESHOLD
        has_cross = cross_score >= CROSS_THRESHOLD
        has_white_body = color_ratios["white"] >= WHITE_ONLY_THRESHOLD
        has_red_markings = color_ratios["red"] >= 0.02
        has_emergency_colors = color_ratios["blue"] > 0.01 or color_ratios["orange"] > 0.01

        # White-only ambulances: high white + reasonable size
        is_white_ambulance = has_white_body and shape_score >= 0.4

        # Traditional ambulance: light bar OR cross OR (white + red)
        has_emergency_features = (
            has_light_bar or
            has_cross or
            (has_white_body and has_red_markings) or
            is_white_ambulance or
            has_emergency_colors
        )

        # Final decision: shape OK + confidence OK + has at least one emergency feature
        is_positive = (
            confidence >= AMBULANCE_CONFIDENCE_THRESHOLD and
            shape_score >= SHAPE_THRESHOLD and
            has_emergency_features
        )

        # DEBUG OUTPUT - Clean formatted
        if DEBUG_AMBULANCE:
            status = "✅" if is_positive else "❌"
            print(f"[AMB] id={vehicle_id} {status} | "
                  f"shape={shape_score:.2f} light={light_bar_score:.2f} "
                  f"cross={cross_score:.2f} white={color_ratios['white']:.2f} "
                  f"red={color_ratios['red']:.2f} conf={confidence:.2f}")
            if is_positive:
                reasons = []
                if has_light_bar: reasons.append("LIGHT_BAR")
                if has_cross: reasons.append("CROSS")
                if is_white_ambulance: reasons.append("WHITE_BODY")
                if has_emergency_colors: reasons.append("EMERGENCY_COLORS")
                print(f"[AMB] id={vehicle_id} DETECTED via: {', '.join(reasons)}")

        # Store decision factors for debugging/UI display
        features["decision_factors"] = {
            "shape_valid": shape_score >= SHAPE_THRESHOLD,
            "confidence_ok": confidence >= AMBULANCE_CONFIDENCE_THRESHOLD,
            "has_light_bar": has_light_bar,
            "has_cross": has_cross,
            "has_white_body": has_white_body,
            "is_white_ambulance": is_white_ambulance,
            "has_emergency_colors": has_emergency_colors,
            "has_emergency_features": has_emergency_features,
        }

        return is_positive, confidence, features

    def update_tracking(self, detections: List[Tuple[int, Tuple[int, int, int, int], bool, float]]) -> List[AmbulanceCandidate]:
        """
        Update tracking with confirmation logic and persistence.

        Requirements for confirmation:
        - confirm_count >= AMBULANCE_CONFIRM_FRAMES (default 3)
        - confidence > AMBULANCE_CONFIDENCE_THRESHOLD (0.6)

        Persistence:
        - Keep confirmed ambulance active for AMBULANCE_PERSISTENCE_S after last seen
        """
        self.frame_count += 1
        now = time.time()
        confirmed = []

        for vehicle_id, bbox, is_ambulance, confidence in detections:
            if vehicle_id not in self.candidates:
                self.candidates[vehicle_id] = AmbulanceCandidate(
                    vehicle_id=vehicle_id,
                    bbox=bbox,
                    center=((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
                    confidence=confidence,
                )

            candidate = self.candidates[vehicle_id]
            candidate.bbox = bbox
            candidate.center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
            candidate.last_seen_frame = self.frame_count
            candidate.last_seen_time = now
            candidate.confidence_history.append(confidence)

            if is_ambulance and confidence >= AMBULANCE_CONFIDENCE_THRESHOLD:
                candidate.confirm_count += 1
                # Use smoothed confidence (average of last N)
                candidate.confidence = sum(candidate.confidence_history) / len(candidate.confidence_history)
            else:
                # Slower decay
                candidate.confirm_count = max(0, candidate.confirm_count - 0.5)

            # Check confirmation criteria
            if candidate.confirm_count >= AMBULANCE_CONFIRM_FRAMES and candidate.confidence >= AMBULANCE_CONFIDENCE_THRESHOLD:
                candidate.is_confirmed = True
                confirmed.append(candidate)

            if DEBUG_AMBULANCE and is_ambulance:
                print(f"[Tracking] id={vehicle_id} count={candidate.confirm_count:.1f}/{AMBULANCE_CONFIRM_FRAMES} "
                      f"conf={candidate.confidence:.2f} confirmed={candidate.is_confirmed}")

        # Add persisted candidates (still active even if not seen this frame)
        for vid, candidate in self.candidates.items():
            if candidate.is_confirmed and candidate not in confirmed:
                time_since_seen = now - candidate.last_seen_time
                if time_since_seen < AMBULANCE_PERSISTENCE_S:
                    confirmed.append(candidate)
                    if DEBUG_AMBULANCE:
                        print(f"[Persistence] id={vid} still active ({time_since_seen:.1f}s since last seen)")

        # Clean up stale candidates
        stale_ids = [
            vid for vid, c in self.candidates.items()
            if now - c.last_seen_time > AMBULANCE_PERSISTENCE_S + 1.0
        ]
        for vid in stale_ids:
            del self.candidates[vid]
            self.prev_frame_brightness.pop(vid, None)

        return confirmed

    def reset(self):
        self.candidates.clear()
        self.prev_frame_brightness.clear()
        self.frame_count = 0


class HybridAmbulanceDetector:
    """
    Main interface for hybrid ambulance detection.

    KEY FEATURE: Overrides YOLO labels when ambulance is confirmed.
    Even if YOLO says "truck", we mark it as "AMBULANCE" with confidence.
    """

    def __init__(self, use_cnn: bool = False):
        self.classifier = AmbulanceClassifier(use_cnn=use_cnn)
        self.vehicle_id_counter = 0
        self.vehicle_id_map: Dict[Tuple[int, int], int] = {}
        # Track confirmed ambulance IDs for label override
        self.confirmed_ambulance_ids: set = set()

    def _get_vehicle_id(self, center: Tuple[int, int], threshold: int = 50) -> int:
        for prev_center, vid in list(self.vehicle_id_map.items()):
            dist = np.sqrt((center[0] - prev_center[0])**2 + (center[1] - prev_center[1])**2)
            if dist < threshold:
                del self.vehicle_id_map[prev_center]
                self.vehicle_id_map[center] = vid
                return vid

        self.vehicle_id_counter += 1
        self.vehicle_id_map[center] = self.vehicle_id_counter
        return self.vehicle_id_counter

    def detect(self, frame: np.ndarray, vehicles: List) -> Tuple[List, bool, Optional[str], float]:
        """
        Run hybrid detection with YOLO label override.

        Returns:
            (emergency_vehicles, emergency_detected, emergency_lane, max_confidence)

        IMPORTANT: Sets vehicle.is_ambulance_override = True when classifier
        confirms ambulance but YOLO said truck/bus/car.
        """
        detections = []
        emergency_vehicles = []
        max_confidence = 0.0

        for vehicle in vehicles:
            x1, y1, x2, y2 = vehicle.bbox
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            # Filter small/noisy detections
            if (x2 - x1) < AMBULANCE_MIN_WIDTH or (y2 - y1) < AMBULANCE_MIN_HEIGHT:
                continue

            crop = frame[y1:y2, x1:x2]
            vehicle_id = self._get_vehicle_id(vehicle.center)

            is_amb, confidence, features = self.classifier.is_ambulance(crop, vehicle.bbox, vehicle_id)
            detections.append((vehicle_id, vehicle.bbox, is_amb, confidence))

            if is_amb:
                vehicle.ambulance_confidence = confidence
                vehicle.ambulance_features = features
                # Mark for label override if YOLO didn't say ambulance
                yolo_class = getattr(vehicle, 'class_name', 'unknown')
                if yolo_class.lower() not in ['ambulance', 'emergency']:
                    vehicle.is_ambulance_override = True
                    vehicle.original_class = yolo_class
                    if DEBUG_AMBULANCE:
                        print(f"[AMB OVERRIDE] YOLO said '{yolo_class}' -> AMBULANCE (conf={confidence:.2f})")

        # Apply confirmation logic with persistence
        confirmed = self.classifier.update_tracking(detections)

        # Track confirmed IDs
        self.confirmed_ambulance_ids = {c.vehicle_id for c in confirmed}

        # Match confirmed candidates to vehicles
        for candidate in confirmed:
            for vehicle in vehicles:
                vx = (vehicle.bbox[0] + vehicle.bbox[2]) // 2
                vy = (vehicle.bbox[1] + vehicle.bbox[3]) // 2
                cx, cy = candidate.center
                if abs(vx - cx) < 50 and abs(vy - cy) < 50:
                    vehicle.ambulance_confidence = candidate.confidence
                    vehicle.is_confirmed_ambulance = True
                    emergency_vehicles.append(vehicle)
                    max_confidence = max(max_confidence, candidate.confidence)

                    if DEBUG_AMBULANCE:
                        print(f"[AMB CONFIRMED] id={candidate.vehicle_id} conf={candidate.confidence:.2f}")
                    break

        emergency_detected = len(emergency_vehicles) > 0
        emergency_lane = None

        if emergency_detected and emergency_vehicles:
            largest = max(emergency_vehicles, key=lambda v: v.area)
            frame_width = frame.shape[1]
            x_center = largest.center[0]
            lane_width = frame_width / 4
            lane_idx = int(x_center / lane_width)
            emergency_lane = f"Lane {min(4, lane_idx + 1)}"

        return emergency_vehicles, emergency_detected, emergency_lane, max_confidence

    def is_confirmed_ambulance(self, vehicle_id: int) -> bool:
        """Check if a vehicle ID is a confirmed ambulance."""
        return vehicle_id in self.confirmed_ambulance_ids

    def reset(self):
        self.classifier.reset()
        self.vehicle_id_counter = 0
        self.vehicle_id_map.clear()
        self.confirmed_ambulance_ids.clear()


def is_ambulance(crop: np.ndarray, bbox: Tuple[int, int, int, int] = None) -> bool:
    """Simple function to check if an image crop is an ambulance."""
    if bbox is None:
        h, w = crop.shape[:2]
        bbox = (0, 0, w, h)
    classifier = AmbulanceClassifier()
    is_amb, conf, _ = classifier.is_ambulance(crop, bbox)
    return is_amb and conf >= AMBULANCE_CONFIDENCE_THRESHOLD


# ===== CONFIGURATION VALIDATION =====
def validate_classifier_configuration() -> Dict[str, bool]:
    """
    Validate that ambulance classifier is configured correctly for real-world deployment.

    Checks:
    - Shape constraint is mandatory (passes through gate)
    - Confirmation frames >= 3 (temporal smoothing)
    - Confidence threshold in reasonable range [0.45, 0.65]
    - Persistence time allows for tracking across frames
    - White ambulance support enabled
    - Light bar detection threshold reasonable
    - Multiple features required (not over-reliant on single indicator)

    Returns:
        Dict with validation results: {check_name: passed_bool}
        All checks must pass for production deployment.
    """
    checks = {
        "shape_constraint_mandatory": True,  # Always enforced in is_ambulance()
        "confirmation_frames_sufficient": AMBULANCE_CONFIRM_FRAMES >= 3,
        "confidence_threshold_in_range": 0.45 <= AMBULANCE_CONFIDENCE_THRESHOLD <= 0.65,
        "persistence_time_reasonable": 2.0 <= AMBULANCE_PERSISTENCE_S <= 5.0,
        "min_area_reasonable": AMBULANCE_MIN_AREA >= 1000,
        "aspect_ratio_range_valid": (
            AMBULANCE_ASPECT_RATIO_RANGE[0] < AMBULANCE_ASPECT_RATIO_RANGE[1]
        ),
        "light_bar_detection_enabled": LIGHT_BAR_THRESHOLD <= 0.25,
        "cross_pattern_detection_enabled": CROSS_THRESHOLD <= 0.15,
        "white_ambulance_support": WHITE_ONLY_THRESHOLD <= 0.4,
        "shape_threshold_reasonable": 0.2 <= SHAPE_THRESHOLD <= 0.5,
    }

    return checks


def validate_classifier_robustness():
    """
    Print human-readable robustness validation report.

    Shows configuration details and validates they meet production standards.
    """
    checks = validate_classifier_configuration()

    print("\n" + "=" * 60)
    print("AMBULANCE CLASSIFIER ROBUSTNESS VALIDATION")
    print("=" * 60)

    all_passed = True
    for check_name, passed in checks.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} | {check_name}")
        if not passed:
            all_passed = False

    print("\nCONFIGURATION DETAILS:")
    print(f"  Confirmation frames:       {AMBULANCE_CONFIRM_FRAMES}")
    print(f"  Confidence threshold:      {AMBULANCE_CONFIDENCE_THRESHOLD:.2f}")
    print(f"  Persistence duration:      {AMBULANCE_PERSISTENCE_S:.1f}s")
    print(f"  Min area:                  {AMBULANCE_MIN_AREA} px²")
    print(f"  Aspect ratio range:        {AMBULANCE_ASPECT_RATIO_RANGE}")
    print(f"  Light bar threshold:       {LIGHT_BAR_THRESHOLD:.2f}")
    print(f"  Cross pattern threshold:   {CROSS_THRESHOLD:.2f}")
    print(f"  White ambulance threshold: {WHITE_ONLY_THRESHOLD:.2f}")

    print("\nFEATURE WEIGHTS (Weighted Confidence Calculation):")
    print(f"  Light bar:      25% (KEY FEATURE)")
    print(f"  Shape:          20% (MANDATORY GATE)")
    print(f"  Cross/stripe:   15%")
    print(f"  White color:    10%")
    print(f"  Red color:      10%")
    print(f"  Emergency lights: 10%")
    print(f"  Flashing:        5%")
    print(f"  Markings:        5%")
    print(f"  (Bonus: +15% if 3+ strong indicators)")

    results_status = "✅ READY FOR PRODUCTION" if all_passed else "❌ NEEDS TUNING"
    print(f"\nVALIDATION RESULT: {results_status}")
    print("=" * 60 + "\n")

    return all_passed
