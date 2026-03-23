"""
Multi-intersection communication abstraction layer.

Provides unified interface for coordinating multiple intersections:
- Currently: Simulated (synchronous, all local)
- Future: API (HTTP/REST to real signal controllers)
- Future: V2X (C-V2X or DSRC for real-time coordination)

This abstraction separates communication logic from traffic control,
making it easy to swap implementations for different deployment scenarios.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Any, Optional
import logging
import time

logger = logging.getLogger(__name__)


@dataclass
class EmergencyAlert:
    """Alert for emergency vehicle passing through intersection."""
    intersection_id: str
    movement: str  # "NS" or "EW"
    eta_seconds: float
    route: List[str]  # List of intersection IDs in corridor
    confidence: float  # 0.0-1.0
    timestamp: float = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()


@dataclass
class SignalCommand:
    """Command to set signal phase."""
    intersection_id: str
    movement: str  # "NS" or "EW"
    phase: str  # "GREEN", "YELLOW", "RED"
    hold_seconds: float
    timestamp: float = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()


class IntersectionCommunicationLayer(ABC):
    """Abstract base class for intersection communication."""

    @abstractmethod
    def send_emergency_alert(self, alert: EmergencyAlert) -> bool:
        """
        Send emergency alert to other intersections.

        Args:
            alert: EmergencyAlert with route and ETA

        Returns:
            True if sent successfully (or queued for delivery)
        """
        pass

    @abstractmethod
    def send_signal_command(self, command: SignalCommand) -> bool:
        """
        Send signal command to a specific intersection.

        Args:
            command: SignalCommand with phase and hold time

        Returns:
            True if sent successfully
        """
        pass

    @abstractmethod
    def report_traffic_density(self, intersection_id: str, lane_counts: Dict[str, int]) -> bool:
        """
        Report current traffic density from an intersection.

        Args:
            intersection_id: ID of reporting intersection
            lane_counts: Dict of lane counts

        Returns:
            True if reported successfully
        """
        pass

    @abstractmethod
    def get_method_name(self) -> str:
        """Return human-readable name of communication method."""
        pass


class SimulatedCommunication(IntersectionCommunicationLayer):
    """
    Simulated communication layer.

    All messages are processed synchronously and locally.
    Used for development, testing, and demo scenarios.
    No real networking required.
    """

    def __init__(self):
        """Initialize simulated communication."""
        self.message_log: List[Dict[str, Any]] = []
        self.max_log_size = 500

    def send_emergency_alert(self, alert: EmergencyAlert) -> bool:
        """
        Simulate sending emergency alert.

        In real deployment, this would send to other intersection controllers.
        In simulation, we just log it.
        """
        message = {
            "type": "emergency_alert",
            "timestamp": time.time(),
            "intersection_id": alert.intersection_id,
            "movement": alert.movement,
            "eta_seconds": alert.eta_seconds,
            "route": alert.route,
            "confidence": alert.confidence,
        }
        self.message_log.append(message)
        self.message_log = self.message_log[-self.max_log_size :]

        logger.debug(
            f"[COMM] Emergency alert: INT={alert.intersection_id}, "
            f"route={alert.route}, conf={alert.confidence:.2f}"
        )
        return True

    def send_signal_command(self, command: SignalCommand) -> bool:
        """
        Simulate sending signal command.

        In real deployment, this would actuate the physical signal.
        In simulation, we just log it.
        """
        message = {
            "type": "signal_command",
            "timestamp": time.time(),
            "intersection_id": command.intersection_id,
            "movement": command.movement,
            "phase": command.phase,
            "hold_seconds": command.hold_seconds,
        }
        self.message_log.append(message)
        self.message_log = self.message_log[-self.max_log_size :]

        logger.debug(
            f"[COMM] Signal command: INT={command.intersection_id}, "
            f"phase={command.phase}, hold={command.hold_seconds:.1f}s"
        )
        return True

    def report_traffic_density(self, intersection_id: str, lane_counts: Dict[str, int]) -> bool:
        """
        Simulate reporting traffic density.

        In real deployment, this would alert other intersections to congestion.
        In simulation, we just log it.
        """
        total = sum(lane_counts.values())
        message = {
            "type": "traffic_report",
            "timestamp": time.time(),
            "intersection_id": intersection_id,
            "lane_counts": dict(lane_counts),
            "total": total,
        }
        self.message_log.append(message)
        self.message_log = self.message_log[-self.max_log_size :]

        logger.debug(f"[COMM] Traffic report: INT={intersection_id}, total={total}")
        return True

    def get_method_name(self) -> str:
        """Return method name."""
        return "simulated_local_communication"

    def get_recent_messages(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get recent communication messages (for debugging/UI)."""
        return self.message_log[-limit:]


class APICommunication(IntersectionCommunicationLayer):
    """
    HTTP API communication layer (future implementation).

    Communicates with signal controllers via REST API.
    Each intersection runs an API server (HTTP/HTTPS).
    """

    def __init__(self, base_urls: Optional[Dict[str, str]] = None):
        """
        Initialize API communication.

        Args:
            base_urls: Dict mapping intersection IDs to their API base URLs
                      Example: {"INT_001": "http://controller1.local:8080", ...}
        """
        self.base_urls = base_urls or {}
        self.timeout = 2.0  # seconds
        self.retry_count = 2

    def send_emergency_alert(self, alert: EmergencyAlert) -> bool:
        """
        Send emergency alert via HTTP POST.

        Endpoint: POST /api/emergency
        Payload:
            {
                "from_intersection_id": ...,
                "movement": "NS" or "EW",
                "eta_seconds": float,
                "route": [...],
                "confidence": float
            }
        """
        # TODO: Implement HTTP client
        # for int_id in alert.route:
        #     url = self.base_urls.get(int_id)
        #     if url:
        #         requests.post(url + "/api/emergency", json={...}, timeout=self.timeout)
        logger.info(f"[API] Would send emergency alert to {alert.route}")
        return True

    def send_signal_command(self, command: SignalCommand) -> bool:
        """
        Send signal command via HTTP POST.

        Endpoint: POST /api/signal/command
        Payload:
            {
                "movement": "NS" or "EW",
                "phase": "GREEN", "YELLOW", "RED",
                "hold_seconds": float
            }
        """
        # TODO: Implement HTTP client
        logger.info(f"[API] Would send signal command to {command.intersection_id}")
        return True

    def report_traffic_density(self, intersection_id: str, lane_counts: Dict[str, int]) -> bool:
        """
        Report traffic density via HTTP POST.

        Endpoint: POST /api/traffic/report
        Payload: { "lane_counts": {...} }
        """
        # TODO: Implement HTTP client
        logger.info(f"[API] Would report traffic for {intersection_id}")
        return True

    def get_method_name(self) -> str:
        """Return method name."""
        return "http_api_communication"


class V2XCommunication(IntersectionCommunicationLayer):
    """
    V2X communication layer (future implementation).

    Uses C-V2X or DSRC for real-time vehicle-to-infrastructure (V2I) communication.
    Requires V2X radio hardware and protocol implementation.
    """

    def __init__(self, radio_interface: Optional[str] = None):
        """
        Initialize V2X communication.

        Args:
            radio_interface: V2X radio interface name (e.g., "dsrc0", "c_v2x0")
        """
        self.radio_interface = radio_interface or "c_v2x0"
        self.is_connected = False

    def send_emergency_alert(self, alert: EmergencyAlert) -> bool:
        """
        Send SPaT (Signal Phase and Timing) message via V2X.

        Uses SPAT PDU format for emergency corridor activation.
        Broadcast to all vehicles in range.
        """
        # TODO: Implement V2X radio transmission
        logger.info(f"[V2X] Would broadcast SPAT: corridor={alert.route}")
        return True

    def send_signal_command(self, command: SignalCommand) -> bool:
        """
        Send signal timing update via V2X SPAT.

        All vehicles in range receive the updated signal phase.
        """
        # TODO: Implement V2X radio transmission
        logger.info(f"[V2X] Would broadcast signal timing for {command.intersection_id}")
        return True

    def report_traffic_density(self, intersection_id: str, lane_counts: Dict[str, int]) -> bool:
        """
        Report traffic density via V2X TIM (Traveler Information Message).

        Broadcast to all vehicles for route planning optimization.
        """
        # TODO: Implement V2X radio transmission
        logger.info(f"[V2X] Would broadcast traffic report for {intersection_id}")
        return True

    def get_method_name(self) -> str:
        """Return method name."""
        return "v2x_broadcast_communication"


def create_communication_layer(
    comm_type: str = "simulated", **kwargs
) -> IntersectionCommunicationLayer:
    """
    Factory function to create appropriate communication layer.

    Args:
        comm_type: "simulated", "api", or "v2x"
        **kwargs: Additional arguments passed to communication layer

    Returns:
        IntersectionCommunicationLayer instance
    """
    if comm_type.lower() == "api":
        base_urls = kwargs.get("base_urls", None)
        return APICommunication(base_urls=base_urls)
    elif comm_type.lower() == "v2x":
        radio_interface = kwargs.get("radio_interface", None)
        return V2XCommunication(radio_interface=radio_interface)
    else:  # default to simulated
        return SimulatedCommunication()
