"""
Deployment configuration for real-world VisionFlow scenarios.

Provides predefined configurations for different deployment levels:
- DEMO: Single camera, simulated everything (development)
- PROTOTYPE: Multi-camera, simulated coordination (testing)
- PILOT: Real signal hardware, simulated coordination (pilot deployment)
- PRODUCTION: Real cameras, real signals, real V2X (full deployment)

Use: config = DeploymentConfig.for_scenario(DeploymentScenario.PRODUCTION)
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class DeploymentScenario(Enum):
    """Deployment level enumeration."""

    DEMO = "demo"  # Development/hackathon
    PROTOTYPE = "prototype"  # Multi-camera setup for testing
    PILOT = "pilot"  # Real signal hardware, simulated coordination
    PRODUCTION = "production"  # Full real-world deployment


@dataclass
class DeploymentConfig:
    """Configuration for a specific deployment scenario."""

    scenario: DeploymentScenario
    camera_mode: str  # "single" or "multi"
    communication_layer: str  # "simulated", "api", "v2x"
    signal_hardware: str  # "simulated", "yongle", "trafficmaster", "semafor", etc.
    ambulance_classifier_mode: str  # "standard", "strict", "permissive"
    num_cameras: int = 1
    max_frame_skip: int = 2  # For performance optimization
    enable_prediction: bool = True
    enable_pedestrian_mode: bool = True

    # Performance tuning
    yolo_confidence: float = 0.35
    ambulance_confidence_threshold: float = 0.52
    ambulance_confirm_frames: int = 3
    signal_green_min_s: float = 5.0
    signal_green_max_s: float = 25.0

    # Real deployment options
    gps_enabled: bool = False
    gps_accuracy_m: float = 10.0
    network_latency_ms: int = 50

    # Advanced
    use_gpu: bool = True
    log_level: str = "INFO"

    def __post_init__(self):
        """Validate configuration."""
        if self.camera_mode not in ("single", "multi"):
            raise ValueError(f"Invalid camera_mode: {self.camera_mode}")
        if self.communication_layer not in ("simulated", "api", "v2x"):
            raise ValueError(f"Invalid communication_layer: {self.communication_layer}")
        if self.ambulance_classifier_mode not in ("standard", "strict", "permissive"):
            raise ValueError(f"Invalid ambulance_classifier_mode: {self.ambulance_classifier_mode}")

    @staticmethod
    def for_scenario(scenario: DeploymentScenario) -> "DeploymentConfig":
        """
        Create deployment config for a specific scenario.

        Args:
            scenario: DeploymentScenario enum value

        Returns:
            DeploymentConfig pre-configured for the scenario
        """
        configs = {
            DeploymentScenario.DEMO: {
                "scenario": DeploymentScenario.DEMO,
                "camera_mode": "single",
                "communication_layer": "simulated",
                "signal_hardware": "simulated",
                "ambulance_classifier_mode": "standard",
                "num_cameras": 1,
                "max_frame_skip": 2,
                "enable_prediction": True,
                "enable_pedestrian_mode": True,
                "yolo_confidence": 0.35,
                "ambulance_confidence_threshold": 0.52,
                "ambulance_confirm_frames": 3,
                "signal_green_min_s": 5.0,
                "signal_green_max_s": 25.0,
                "gps_enabled": False,
                "use_gpu": True,
                "log_level": "DEBUG",
                "network_latency_ms": 0,
            },
            DeploymentScenario.PROTOTYPE: {
                "scenario": DeploymentScenario.PROTOTYPE,
                "camera_mode": "multi",
                "communication_layer": "simulated",
                "signal_hardware": "simulated",
                "ambulance_classifier_mode": "standard",
                "num_cameras": 4,
                "max_frame_skip": 2,
                "enable_prediction": True,
                "enable_pedestrian_mode": True,
                "yolo_confidence": 0.35,
                "ambulance_confidence_threshold": 0.52,
                "ambulance_confirm_frames": 3,
                "signal_green_min_s": 5.0,
                "signal_green_max_s": 25.0,
                "gps_enabled": False,
                "use_gpu": True,
                "log_level": "INFO",
                "network_latency_ms": 0,
            },
            DeploymentScenario.PILOT: {
                "scenario": DeploymentScenario.PILOT,
                "camera_mode": "multi",
                "communication_layer": "api",
                "signal_hardware": "real",
                "ambulance_classifier_mode": "standard",
                "num_cameras": 4,
                "max_frame_skip": 1,  # No frame skip with real hardware
                "enable_prediction": True,
                "enable_pedestrian_mode": True,
                "yolo_confidence": 0.40,
                "ambulance_confidence_threshold": 0.55,
                "ambulance_confirm_frames": 3,
                "signal_green_min_s": 5.0,
                "signal_green_max_s": 25.0,
                "gps_enabled": True,
                "gps_accuracy_m": 15.0,
                "use_gpu": True,
                "log_level": "INFO",
                "network_latency_ms": 100,
            },
            DeploymentScenario.PRODUCTION: {
                "scenario": DeploymentScenario.PRODUCTION,
                "camera_mode": "multi",
                "communication_layer": "v2x",
                "signal_hardware": "real",
                "ambulance_classifier_mode": "strict",
                "num_cameras": 4,
                "max_frame_skip": 1,  # No frame skip with real vehicle safety
                "enable_prediction": True,
                "enable_pedestrian_mode": True,
                "yolo_confidence": 0.45,
                "ambulance_confidence_threshold": 0.60,
                "ambulance_confirm_frames": 5,  # Higher threshold for reliability
                "signal_green_min_s": 5.0,
                "signal_green_max_s": 30.0,
                "gps_enabled": True,
                "gps_accuracy_m": 5.0,
                "use_gpu": True,
                "log_level": "WARNING",
                "network_latency_ms": 150,
            },
        }

        cfg = configs.get(scenario)
        if not cfg:
            raise ValueError(f"Unknown scenario: {scenario}")

        return DeploymentConfig(**cfg)

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary (for serialization)."""
        return {
            "scenario": self.scenario.value,
            "camera_mode": self.camera_mode,
            "communication_layer": self.communication_layer,
            "signal_hardware": self.signal_hardware,
            "ambulance_classifier_mode": self.ambulance_classifier_mode,
            "num_cameras": self.num_cameras,
            "max_frame_skip": self.max_frame_skip,
            "yolo_confidence": self.yolo_confidence,
            "ambulance_confidence_threshold": self.ambulance_confidence_threshold,
            "ambulance_confirm_frames": self.ambulance_confirm_frames,
            "signal_green_min_s": self.signal_green_min_s,
            "signal_green_max_s": self.signal_green_max_s,
            "gps_enabled": self.gps_enabled,
            "use_gpu": self.use_gpu,
            "log_level": self.log_level,
        }

    def apply_to_env(self) -> None:
        """
        Apply configuration to environment variables and logging.

        Useful for applying config at startup.
        """
        import os
        import logging as py_logging

        os.environ["CAMERA_MODE"] = self.camera_mode
        os.environ["YOLO_CONFIDENCE"] = str(self.yolo_confidence)
        os.environ["AMBULANCE_CONFIDENCE_THRESHOLD"] = str(self.ambulance_confidence_threshold)
        os.environ["AMBULANCE_CONFIRM_FRAMES"] = str(self.ambulance_confirm_frames)

        # Set logging level
        logging.setLevel(getattr(py_logging, self.log_level, py_logging.INFO))

        logger.info(f"Applied deployment config for: {self.scenario.value}")

    def get_description(self) -> str:
        """Get human-readable description of configuration."""
        desc_parts = [
            f"Scenario: {self.scenario.value}",
            f"Cameras: {self.num_cameras} ({self.camera_mode})",
            f"Communication: {self.communication_layer}",
            f"Signal hardware: {self.signal_hardware}",
            f"Ambulance detection: {self.ambulance_classifier_mode}",
            f"Performance: GPU={self.use_gpu}, Frame skip max={self.max_frame_skip}",
        ]
        return "\n".join(desc_parts)


# Scenario examples for documentation
SCENARIO_EXAMPLES = {
    "demo": """
# Development Demo Setup
config = DeploymentConfig.for_scenario(DeploymentScenario.DEMO)
# - Single webcam or video file
# - All simulated (no real hardware needed)
# - Good for: hackathons, development, learning
    """,
    "prototype": """
# Multi-Camera Testing Setup
config = DeploymentConfig.for_scenario(DeploymentScenario.PROTOTYPE)
# - 4 cameras capturing each approach
# - Simulated signal coordination
# - Good for: R&D, field testing, concept validation
    """,
    "pilot": """
# Real Signal Hardware Deployment
config = DeploymentConfig.for_scenario(DeploymentScenario.PILOT)
# - 4 real cameras, real signals
# - API-based communication to signal controllers
# - Good for: pilot city deployment, evaluate real-world performance
    """,
    "production": """
# Full Production Deployment
config = DeploymentConfig.for_scenario(DeploymentScenario.PRODUCTION)
# - 4 real cameras, real signals
# - V2X communication for emergency coordination
# - GPS integration for route optimization
# - Strict ambulance detection (higher confidence threshold)
# - Good for: high-traffic urban intersections, emergency response
    """,
}
