"""
Configuration settings for the Traffic Flow Optimizer
"""
import os
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "weights"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if not exist
MODELS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# YOLOv8 Configuration
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolov8s.pt")  # small model - better accuracy
YOLO_CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.35"))  # lower threshold for more detections
YOLO_IOU_THRESHOLD = float(os.getenv("YOLO_IOU_THRESHOLD", "0.5"))

# Vehicle classes from COCO dataset
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle", 
    5: "bus",
    7: "truck",
    1: "bicycle"
}

# Emergency vehicle detection (color-based) - Legacy
EMERGENCY_COLORS = {
    "red": [(0, 100, 100), (10, 255, 255)],      # Fire truck, ambulance lights
    "blue": [(100, 100, 100), (130, 255, 255)],  # Police lights
    "white": [(0, 0, 200), (180, 30, 255)]       # Ambulance body
}

# -------- Hybrid Ambulance Detection (Stage 2) --------
# Confirmation frames required before triggering emergency
AMBULANCE_CONFIRM_FRAMES = int(os.getenv("AMBULANCE_CONFIRM_FRAMES", "3"))

# Color thresholds for ambulance classification
AMBULANCE_WHITE_RATIO_MIN = float(os.getenv("AMBULANCE_WHITE_RATIO_MIN", "0.25"))  # Min white coverage
AMBULANCE_RED_RATIO_MIN = float(os.getenv("AMBULANCE_RED_RATIO_MIN", "0.03"))      # Min red coverage
AMBULANCE_CROSS_RATIO_MIN = float(os.getenv("AMBULANCE_CROSS_RATIO_MIN", "0.15"))  # Red cross pattern score

# Shape constraints - RELAXED for better detection
AMBULANCE_MIN_AREA = int(os.getenv("AMBULANCE_MIN_AREA", "2500"))  # Minimum bbox area in pixels
AMBULANCE_ASPECT_RATIO_RANGE = (
    float(os.getenv("AMBULANCE_ASPECT_RATIO_MIN", "0.8")),  # More square vehicles allowed
    float(os.getenv("AMBULANCE_ASPECT_RATIO_MAX", "4.5"))   # Wider range
)

# Flashing light detection
AMBULANCE_FLASH_DETECT_ENABLED = os.getenv("AMBULANCE_FLASH_DETECT", "true").lower() == "true"

# Debug mode
DEBUG_AMBULANCE = os.getenv("DEBUG_AMBULANCE", "true").lower() == "true"

# Use CNN classifier (requires torch, optional)
AMBULANCE_USE_CNN = os.getenv("AMBULANCE_USE_CNN", "false").lower() == "true"

# Traffic density thresholds
DENSITY_THRESHOLDS = {
    "low": 10,       # vehicles < 10
    "medium": 25,    # 10 <= vehicles < 25
    "high": 40,      # 25 <= vehicles < 40
    "critical": 100  # vehicles >= 40
}

# Signal timing (seconds)
SIGNAL_TIMING = {
    "low": {"green": 15, "yellow": 3, "red": 45},
    "medium": {"green": 30, "yellow": 3, "red": 30},
    "high": {"green": 45, "yellow": 3, "red": 15},
    "critical": {"green": 60, "yellow": 3, "red": 10}
}

# LSTM Model Configuration
LSTM_SEQUENCE_LENGTH = 24  # Hours of historical data
LSTM_PREDICTION_HORIZON = 6  # Hours to predict ahead
LSTM_HIDDEN_UNITS = 64
LSTM_EPOCHS = 100
LSTM_BATCH_SIZE = 32

# Video Processing
VIDEO_FPS = 30
FRAME_SKIP = 5  # Process every 5th frame for efficiency
RESIZE_WIDTH = 640
RESIZE_HEIGHT = 480

# Dashboard refresh rate (seconds)
DASHBOARD_REFRESH_RATE = 2

# -------- CAMERA CONFIGURATION --------
# Demo mode: Single camera with virtual lane division
# Real mode: Multiple cameras, one per approach
#
# DEPLOYMENT MODES:
#
# 1. SINGLE CAMERA (Demo/Prototype)
#    - One camera captures entire intersection
#    - Frame divided into 4 virtual lanes by X-position
#    - Use case: Hackathon, testing, proof-of-concept
#    - Set: CAMERA_MODE="single"
#
# 2. MULTI-CAMERA (Production)
#    - 4 separate cameras, one per approach direction
#    - North camera → Lane 1 (NORTH), East camera → Lane 2, etc.
#    - Superior accuracy for complex intersections
#    - Requires camera synchronization (NTP recommended)
#    - Set: CAMERA_MODE="multi"
#    - Configure: MULTI_CAMERA_FEEDS with your camera URLs
#
# Camera mode: "single" (demo) or "multi" (real deployment)
CAMERA_MODE = os.getenv("CAMERA_MODE", "single")

# Lane-to-Direction mapping
# In single-camera mode: lanes are virtual divisions of the frame
# In multi-camera mode: each camera feeds one lane/direction
LANE_DIRECTION_MAP = {
    "Lane 1": {"direction": "NORTH", "movement": "NS", "camera_id": "cam_north"},
    "Lane 2": {"direction": "EAST",  "movement": "EW", "camera_id": "cam_east"},
    "Lane 3": {"direction": "SOUTH", "movement": "NS", "camera_id": "cam_south"},
    "Lane 4": {"direction": "WEST",  "movement": "EW", "camera_id": "cam_west"},
}

# For multi-camera mode: camera feed URLs
MULTI_CAMERA_FEEDS = {
    "cam_north": {"name": "North Approach", "url": "rtsp://cam1.local/stream", "lane": "Lane 1"},
    "cam_east":  {"name": "East Approach",  "url": "rtsp://cam2.local/stream", "lane": "Lane 2"},
    "cam_south": {"name": "South Approach", "url": "rtsp://cam3.local/stream", "lane": "Lane 3"},
    "cam_west":  {"name": "West Approach",  "url": "rtsp://cam4.local/stream", "lane": "Lane 4"},
}

# -------- Modular traffic-control constants --------
LANE_IDS = ["Lane 1", "Lane 2", "Lane 3", "Lane 4"]

PHASE_GROUPS = {
    "NORTH_SOUTH": ["Lane 1", "Lane 3"],
    "EAST_WEST": ["Lane 2", "Lane 4"],
}

MOVEMENT_GROUPS = {
    "NS": ["Lane 1", "Lane 3"],
    "EW": ["Lane 2", "Lane 4"],
}

SIGNAL_GREEN_MIN_S = float(os.getenv("SIGNAL_GREEN_MIN_S", "5.0"))
SIGNAL_GREEN_MAX_S = float(os.getenv("SIGNAL_GREEN_MAX_S", "25.0"))
SIGNAL_YELLOW_S = float(os.getenv("SIGNAL_YELLOW_S", "2.0"))
SIGNAL_RED_S = float(os.getenv("SIGNAL_RED_S", "1.0"))

PEDESTRIAN_DURATION_S = float(os.getenv("PEDESTRIAN_DURATION_S", "5.0"))
PEDESTRIAN_LOW_TRAFFIC_THRESHOLD = int(os.getenv("PEDESTRIAN_LOW_TRAFFIC_THRESHOLD", "4"))

EMERGENCY_MANUAL_DURATION_S = float(os.getenv("EMERGENCY_MANUAL_DURATION_S", "16.0"))
EMERGENCY_AUTO_HOLD_S = float(os.getenv("EMERGENCY_AUTO_HOLD_S", "20.0"))
EMERGENCY_GONE_TIMEOUT_S = float(os.getenv("EMERGENCY_GONE_TIMEOUT_S", "3.0"))

# Camera feeds (example URLs - replace with actual CCTV feeds)
CAMERA_FEEDS = {
    "intersection_1": {
        "name": "Main St & 1st Ave",
        "url": "rtsp://camera1.local/stream",
        "type": "rtsp"
    },
    "intersection_2": {
        "name": "Highway Junction",
        "url": "rtsp://camera2.local/stream",
        "type": "rtsp"
    },
    "intersection_3": {
        "name": "Downtown Square",
        "url": "rtsp://camera3.local/stream",
        "type": "rtsp"
    },
    "intersection_4": {
        "name": "Industrial Zone",
        "url": "rtsp://camera4.local/stream",
        "type": "rtsp"
    }
}
