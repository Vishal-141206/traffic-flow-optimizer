"""
Multi-camera abstraction layer for VisionFlow.

Provides unified interface for both single-camera (demo) and multi-camera (production) modes.
- Single mode: Position-based lane assignment (virtual lanes)
- Multi mode: Camera-to-lane direct mapping (real cameras)

This abstraction makes it easy to switch between deployment modes without
changing detection or control logic.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
import logging

logger = logging.getLogger(__name__)


class CameraInputLayer(ABC):
    """Abstract base class for camera input handling."""

    @abstractmethod
    def get_lane_counts(self, vehicles: List[Any], frame_width: int = 640) -> Dict[str, int]:
        """
        Get vehicle counts aggregated by lane/direction.

        Args:
            vehicles: List of detected vehicles with center coordinates
            frame_width: Width of frame (for position-based calculation)

        Returns:
            Dict mapping lane names to vehicle counts
            Example: {"Lane 1": 5, "Lane 2": 3, "Lane 3": 2, "Lane 4": 4}
        """
        pass

    @abstractmethod
    def get_method_name(self) -> str:
        """Return human-readable name of the input method."""
        pass


class SingleCameraInput(CameraInputLayer):
    """
    Single-camera mode (demo/prototype).

    Divides frame into 4 vertical lanes based on vehicle center X-coordinate.
    Works well for bird's-eye or wide-angle views of single intersection.

    Lane mapping (640px frame width):
        Lane 1 (NORTH): x < 160
        Lane 2 (EAST):  160 <= x < 320
        Lane 3 (SOUTH): 320 <= x < 480
        Lane 4 (WEST):  x >= 480
    """

    def __init__(self, num_lanes: int = 4):
        """Initialize single-camera input."""
        self.num_lanes = num_lanes

    def get_lane_counts(self, vehicles: List[Any], frame_width: int = 640) -> Dict[str, int]:
        """
        Calculate lane counts from vehicle positions in single frame.

        Position-based assignment: vehicle x-coordinate / (frame_width / num_lanes)
        """
        lane_counts = {f"Lane {idx + 1}": 0 for idx in range(self.num_lanes)}

        if not vehicles or frame_width <= 0:
            return lane_counts

        lane_width = frame_width / max(1, self.num_lanes)

        for vehicle in vehicles:
            x_center = vehicle.center[0]
            lane_idx = min(self.num_lanes - 1, max(0, int(x_center / lane_width)))
            lane_counts[f"Lane {lane_idx + 1}"] += 1

        return lane_counts

    def get_method_name(self) -> str:
        """Return method name."""
        return "single_camera_position_based"


class MultiCameraInput(CameraInputLayer):
    """
    Multi-camera mode (real deployment).

    Aggregates vehicle counts from separate camera feeds mapped directly to lanes.
    Each camera monitors one approach direction.

    Camera-to-lane mapping:
        cam_north -> Lane 1 (NORTH approach)
        cam_east  -> Lane 2 (EAST approach)
        cam_south -> Lane 3 (SOUTH approach)
        cam_west  -> Lane 4 (WEST approach)
    """

    def __init__(self, camera_to_lane_map: Optional[Dict[str, str]] = None):
        """
        Initialize multi-camera input.

        Args:
            camera_to_lane_map: Dict mapping camera IDs to lane names.
                               Default: standard 4-camera configuration
        """
        if camera_to_lane_map is None:
            camera_to_lane_map = {
                "cam_north": "Lane 1",
                "cam_east": "Lane 2",
                "cam_south": "Lane 3",
                "cam_west": "Lane 4",
            }
        self.camera_to_lane_map = camera_to_lane_map
        self.lane_to_camera_map = {v: k for k, v in camera_to_lane_map.items()}

    def set_camera_map(self, camera_to_lane_map: Dict[str, str]) -> None:
        """Update camera-to-lane mapping."""
        self.camera_to_lane_map = camera_to_lane_map
        self.lane_to_camera_map = {v: k for k, v in camera_to_lane_map.items()}

    def get_lane_counts(self, vehicles: List[Any], frame_width: int = 640) -> Dict[str, int]:
        """
        Aggregate vehicle counts by lane (no position-based division).

        In multi-camera mode, each vehicle already belongs to a specific camera
        which maps directly to a lane. This method would be called separately
        for each camera's detection set.

        Note: This base implementation counts all vehicles in the provided list
        as belonging to "Lane 1". Actual integration at DetectionService level
        handles per-camera separation.
        """
        # In production, DetectionService would:
        # 1. Process each camera separately
        # 2. Pass camera_id parameter (future enhancement)
        # 3. Map results via camera_to_lane_map

        lane_counts = {lane: 0 for lane in self.camera_to_lane_map.values()}

        # For now, sum all vehicles
        total = len(vehicles)
        if total > 0 and lane_counts:
            lane_counts[list(lane_counts.keys())[0]] = total

        return lane_counts

    def aggregate_camera_counts(self, per_camera_counts: Dict[str, int]) -> Dict[str, int]:
        """
        Aggregate vehicle counts from multiple camera feeds.

        Args:
            per_camera_counts: Dict mapping camera IDs to vehicle counts
                              Example: {"cam_north": 5, "cam_east": 3, ...}

        Returns:
            Dict mapping lane names to aggregated counts
            Example: {"Lane 1": 5, "Lane 2": 3, "Lane 3": 0, "Lane 4": 2}
        """
        lane_counts = {lane: 0 for lane in self.camera_to_lane_map.values()}

        for camera_id, count in per_camera_counts.items():
            lane_name = self.camera_to_lane_map.get(camera_id)
            if lane_name:
                lane_counts[lane_name] = count
            else:
                logger.warning(f"Unknown camera ID: {camera_id}")

        return lane_counts

    def get_method_name(self) -> str:
        """Return method name."""
        return "multi_camera_feed_aggregation"


def create_input_layer(camera_mode: str = "single", **kwargs) -> CameraInputLayer:
    """
    Factory function to create appropriate input layer.

    Args:
        camera_mode: "single" (demo) or "multi" (production)
        **kwargs: Additional arguments passed to input layer

    Returns:
        CameraInputLayer instance (SingleCameraInput or MultiCameraInput)
    """
    if camera_mode.lower() == "multi":
        camera_to_lane_map = kwargs.get("camera_to_lane_map", None)
        return MultiCameraInput(camera_to_lane_map=camera_to_lane_map)
    else:  # default to single
        num_lanes = kwargs.get("num_lanes", 4)
        return SingleCameraInput(num_lanes=num_lanes)
