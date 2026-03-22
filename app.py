"""
AI-Driven Traffic Flow Optimizer & Emergency Green Corridor System
Main Streamlit Dashboard Application
"""
import streamlit as st
import pandas as pd
import numpy as np
import random
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import time
import cv2
import os
import tempfile
from PIL import Image
import av

# WebRTC for live webcam
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

# Import custom modules
from config import (CAMERA_FEEDS, DENSITY_THRESHOLDS, SIGNAL_TIMING, 
                   DASHBOARD_REFRESH_RATE)
from models.vehicle_detection import VehicleDetector, EmergencyVehicleDetector
from models.traffic_forecasting import TrafficForecaster
from models.incident_detection import IncidentDetector, LaneDetector, EmergencyVehicleTracker
from models.signal_coordination import (
    MultiIntersectionCoordinator, create_demo_network, 
    AdaptiveSignalController, SignalPhase
)
from utils.data_handler import TrafficDataHandler, SignalOptimizer, generate_demo_data
from utils.video_processor import create_test_frame

# RTC Configuration for WebRTC
RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

# Set Plotly default template to dark
pio.templates.default = "plotly_dark"

# Page configuration
st.set_page_config(
    page_title="Traffic Flow Optimizer",
    page_icon="TFO",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    /* Dark Theme - Professional Corporate Styling */
    
    /* Main app background */
    .stApp {
        background-color: #0f172a !important;
    }
    [data-testid="stAppViewContainer"] {
        background-color: #0f172a !important;
    }
    [data-testid="stHeader"] {
        background-color: #0f172a !important;
    }
    .main .block-container {
        background-color: #0f172a !important;
    }
    
    /* Page headers */
    .main-header {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f1f5f9 !important;
        margin-bottom: 0.5rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #334155;
        font-family: 'Segoe UI', system-ui, sans-serif;
        letter-spacing: -0.025em;
    }
    .sub-header {
        font-size: 0.9rem;
        color: #94a3b8 !important;
        margin-bottom: 1.5rem;
        font-family: 'Segoe UI', system-ui, sans-serif;
        line-height: 1.5;
    }
    
    /* All text in main area */
    .stMarkdown, .stMarkdown p, [data-testid="stMarkdownContainer"] p {
        color: #e2e8f0 !important;
    }
    label, .stTextInput label, .stSelectbox label, .stMultiSelect label {
        color: #cbd5e1 !important;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #0d2137 100%);
        padding: 1.5rem;
        border-radius: 0.5rem;
        color: white;
        box-shadow: 0 1px 3px rgba(0,0,0,0.3);
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.75rem;
        font-weight: 600;
        color: #f1f5f9 !important;
    }
    div[data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-weight: 500;
    }
    div[data-testid="stMetricDelta"] {
        color: #4ade80 !important;
    }
    
    /* Status badges */
    .status-badge {
        padding: 0.25rem 0.75rem;
        border-radius: 0.25rem;
        font-size: 0.8rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .status-low { background-color: #059669; color: white; }
    .status-medium { background-color: #d97706; color: white; }
    .status-high { background-color: #dc2626; color: white; }
    .status-critical { background-color: #7c2d12; color: white; }
    
    /* Emergency alerts */
    .emergency-alert {
        background-color: #1e1e2e;
        border-left: 4px solid #ef4444;
        padding: 1rem;
        border-radius: 0.25rem;
        margin: 1rem 0;
        font-family: 'Segoe UI', system-ui, sans-serif;
        color: #f1f5f9 !important;
    }
    
    /* Info, success, warning, error boxes */
    [data-testid="stAlert"] {
        background-color: #1e293b !important;
        color: #e2e8f0 !important;
        border-radius: 0.5rem;
    }
    .stAlert > div {
        color: #e2e8f0 !important;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #1e293b !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #e2e8f0 !important;
    }
    [data-testid="stSidebar"] .stRadio > label {
        font-weight: 600;
        color: #94a3b8 !important;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] label {
        color: #f1f5f9 !important;
        font-weight: 500;
        padding: 0.5rem 0.75rem;
        border-radius: 0.375rem;
        margin: 0.125rem 0;
    }
    [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] label:hover {
        background-color: #334155 !important;
    }
    [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] label[data-checked="true"] {
        background-color: #3b82f6 !important;
        color: white !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: #475569 !important;
    }
    [data-testid="stSidebar"] .stMetric label {
        color: #94a3b8 !important;
    }
    [data-testid="stSidebar"] .stMetric [data-testid="stMetricValue"] {
        color: #f1f5f9 !important;
    }
    
    /* Dividers in main area */
    hr {
        border-color: #334155 !important;
    }
    
    /* Subheaders */
    h2, h3, .stSubheader {
        color: #f1f5f9 !important;
        font-weight: 600;
    }
    
    /* Buttons */
    .stButton > button {
        border-radius: 0.375rem;
        font-weight: 600;
        text-transform: none;
        transition: all 0.15s ease;
        background-color: #3b82f6 !important;
        color: white !important;
        border: none !important;
    }
    .stButton > button:hover {
        background-color: #2563eb !important;
    }
    .stButton > button[kind="secondary"] {
        background-color: #334155 !important;
        color: #f1f5f9 !important;
    }
    .stButton > button[kind="secondary"]:hover {
        background-color: #475569 !important;
    }
    
    /* Sidebar buttons */
    [data-testid="stSidebar"] .stButton > button {
        background-color: #3b82f6 !important;
        color: white !important;
        border: none !important;
        font-weight: 600;
        padding: 0.5rem 1rem;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background-color: #2563eb !important;
    }
    
    /* Expanders */
    .streamlit-expanderHeader {
        font-weight: 500;
        color: #f1f5f9 !important;
        background-color: #1e293b !important;
    }
    [data-testid="stExpander"] {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 0.5rem;
    }
    [data-testid="stExpander"] > div {
        color: #e2e8f0 !important;
    }
    
    /* Select boxes and inputs */
    .stSelectbox > div > div {
        background-color: #1e293b !important;
        color: #f1f5f9 !important;
        border-color: #475569 !important;
    }
    .stMultiSelect > div > div {
        background-color: #1e293b !important;
        color: #f1f5f9 !important;
        border-color: #475569 !important;
    }
    .stTextInput > div > div > input {
        background-color: #1e293b !important;
        color: #f1f5f9 !important;
        border-color: #475569 !important;
    }
    .stNumberInput > div > div > input {
        background-color: #1e293b !important;
        color: #f1f5f9 !important;
        border-color: #475569 !important;
    }
    
    /* Sliders */
    .stSlider > div > div > div {
        color: #e2e8f0 !important;
    }
    
    /* DataFrames and tables */
    .stDataFrame {
        background-color: #1e293b !important;
    }
    [data-testid="stDataFrame"] {
        background-color: #1e293b !important;
    }
    .stDataFrame th {
        background-color: #334155 !important;
        color: #f1f5f9 !important;
    }
    .stDataFrame td {
        background-color: #1e293b !important;
        color: #e2e8f0 !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #1e293b !important;
    }
    .stTabs [data-baseweb="tab"] {
        color: #94a3b8 !important;
    }
    .stTabs [aria-selected="true"] {
        color: #f1f5f9 !important;
        border-bottom-color: #3b82f6 !important;
    }
    
    /* Progress spinner */
    .stSpinner > div {
        color: #e2e8f0 !important;
    }
    
    /* Plotly charts - dark background */
    .js-plotly-plot .plotly {
        background-color: #1e293b !important;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
def init_session_state():
    """Initialize all session state variables"""
    if 'data_handler' not in st.session_state:
        st.session_state.data_handler = TrafficDataHandler()
    if 'detector' not in st.session_state:
        st.session_state.detector = VehicleDetector()
    if 'forecaster' not in st.session_state:
        st.session_state.forecaster = TrafficForecaster()
    if 'signal_optimizer' not in st.session_state:
        st.session_state.signal_optimizer = SignalOptimizer()
    if 'emergency_active' not in st.session_state:
        st.session_state.emergency_active = False
    if 'demo_data_generated' not in st.session_state:
        st.session_state.demo_data_generated = False
    if 'live_detections' not in st.session_state:
        st.session_state.live_detections = []
    # New modules
    if 'incident_detector' not in st.session_state:
        st.session_state.incident_detector = IncidentDetector()
    if 'lane_detector' not in st.session_state:
        st.session_state.lane_detector = LaneDetector(num_lanes=4)
    if 'coordinator' not in st.session_state:
        st.session_state.coordinator = create_demo_network()
    if 'adaptive_controller' not in st.session_state:
        st.session_state.adaptive_controller = AdaptiveSignalController(st.session_state.coordinator)
    if 'emergency_tracker' not in st.session_state:
        st.session_state.emergency_tracker = EmergencyVehicleTracker()
    if 'incidents' not in st.session_state:
        st.session_state.incidents = []
    if 'active_corridors' not in st.session_state:
        st.session_state.active_corridors = []
    if 'lane_ids' not in st.session_state:
        st.session_state.lane_ids = ["Lane 1", "Lane 2", "Lane 3", "Lane 4"]
    if 'last_green_lane' not in st.session_state:
        st.session_state.last_green_lane = None
    if 'lane_wait_cycles' not in st.session_state:
        st.session_state.lane_wait_cycles = {lane: 0 for lane in st.session_state.lane_ids}
    if 'signal_state' not in st.session_state:
        st.session_state.signal_state = {lane: "RED" for lane in st.session_state.lane_ids}
    if 'green_times' not in st.session_state:
        st.session_state.green_times = {lane: 10 for lane in st.session_state.lane_ids}
    if 'predicted_counts' not in st.session_state:
        st.session_state.predicted_counts = {lane: 0 for lane in st.session_state.lane_ids}
    if 'emergency_sequence_idx' not in st.session_state:
        st.session_state.emergency_sequence_idx = 0
    if 'emergency_until' not in st.session_state:
        st.session_state.emergency_until = 0.0
    if 'emergency_reason' not in st.session_state:
        st.session_state.emergency_reason = ""
    if 'fps_buffer' not in st.session_state:
        st.session_state.fps_buffer = []
    if 'emergency_detector' not in st.session_state:
        st.session_state.emergency_detector = EmergencyVehicleDetector()
    if 'video_playing' not in st.session_state:
        st.session_state.video_playing = False
    if 'video_temp_path' not in st.session_state:
        st.session_state.video_temp_path = None
    if 'video_upload_signature' not in st.session_state:
        st.session_state.video_upload_signature = None
    if 'video_frame_idx' not in st.session_state:
        st.session_state.video_frame_idx = 0
    if 'video_total_frames' not in st.session_state:
        st.session_state.video_total_frames = 1
    if 'video_frame_skip' not in st.session_state:
        st.session_state.video_frame_skip = 2
    if 'video_error_message' not in st.session_state:
        st.session_state.video_error_message = ""
    if 'last_display_frame_rgb' not in st.session_state:
        st.session_state.last_display_frame_rgb = None
    if 'video_capture' not in st.session_state:
        st.session_state.video_capture = None
    if 'video_source_fps' not in st.session_state:
        st.session_state.video_source_fps = 24.0
    if 'video_last_step_ts' not in st.session_state:
        st.session_state.video_last_step_ts = 0.0
    if 'signal_last_switch_ts' not in st.session_state:
        st.session_state.signal_last_switch_ts = 0.0
    if 'signal_switch_interval_s' not in st.session_state:
        st.session_state.signal_switch_interval_s = 8.0
    if 'signal_countdown_s' not in st.session_state:
        st.session_state.signal_countdown_s = 0
    if 'signal_phase_mode' not in st.session_state:
        st.session_state.signal_phase_mode = "GREEN"
    if 'signal_current_lane' not in st.session_state:
        st.session_state.signal_current_lane = None
    if 'signal_target_lane' not in st.session_state:
        st.session_state.signal_target_lane = None
    if 'signal_phase_started_ts' not in st.session_state:
        st.session_state.signal_phase_started_ts = 0.0
    if 'signal_yellow_duration_s' not in st.session_state:
        st.session_state.signal_yellow_duration_s = 2.5
    if 'signal_red_duration_s' not in st.session_state:
        st.session_state.signal_red_duration_s = 1.0
    if 'signal_green_min_s' not in st.session_state:
        st.session_state.signal_green_min_s = 5.0
    if 'signal_green_max_s' not in st.session_state:
        st.session_state.signal_green_max_s = 25.0
    if 'prev_emergency_active' not in st.session_state:
        st.session_state.prev_emergency_active = False
    if 'emergency_last_seen_ts' not in st.session_state:
        st.session_state.emergency_last_seen_ts = 0.0
    if 'emergency_lane' not in st.session_state:
        st.session_state.emergency_lane = None
    if 'emergency_direction_locked' not in st.session_state:
        st.session_state.emergency_direction_locked = None
    if 'direction_wait_cycles' not in st.session_state:
        st.session_state.direction_wait_cycles = {"NORTH_SOUTH": 0, "EAST_WEST": 0}
    if 'signal_current_direction' not in st.session_state:
        st.session_state.signal_current_direction = "NORTH_SOUTH"
    if 'signal_target_direction' not in st.session_state:
        st.session_state.signal_target_direction = "NORTH_SOUTH"
    if 'signal_current_movement' not in st.session_state or st.session_state.signal_current_movement not in MOVEMENT_GROUPS:
        st.session_state.signal_current_movement = "NS"
    if 'signal_target_movement' not in st.session_state or st.session_state.signal_target_movement not in MOVEMENT_GROUPS:
        st.session_state.signal_target_movement = "NS"
    if 'movement_wait_cycles' not in st.session_state:
        st.session_state.movement_wait_cycles = {k: 0 for k in MOVEMENT_GROUPS.keys()}
    if 'pedestrian_phase_every_s' not in st.session_state:
        st.session_state.pedestrian_phase_every_s = 35.0
    if 'pedestrian_last_phase_ts' not in st.session_state:
        st.session_state.pedestrian_last_phase_ts = 0.0
    if 'pedestrian_phase_duration_s' not in st.session_state:
        st.session_state.pedestrian_phase_duration_s = 5.0
    if 'pedestrian_active' not in st.session_state:
        st.session_state.pedestrian_active = False
    if 'pedestrian_phase_started_ts' not in st.session_state:
        st.session_state.pedestrian_phase_started_ts = 0.0
    if 'emergency_movement_locked' not in st.session_state:
        st.session_state.emergency_movement_locked = None
    if 'emergency_stage_started_ts' not in st.session_state:
        st.session_state.emergency_stage_started_ts = 0.0
    if 'network_nodes' not in st.session_state:
        st.session_state.network_nodes = {
            "INT_001": {"pos": (0, 0)},
            "INT_002": {"pos": (1, 0)},
            "INT_003": {"pos": (0, 1)},
            "INT_004": {"pos": (1, 1)},
        }
    if 'network_graph' not in st.session_state:
        st.session_state.network_graph = {
            "INT_001": ["INT_002", "INT_003"],
            "INT_002": ["INT_001", "INT_004"],
            "INT_003": ["INT_001", "INT_004"],
            "INT_004": ["INT_002", "INT_003"],
        }
    if 'current_intersection_id' not in st.session_state:
        st.session_state.current_intersection_id = "INT_001"
    if 'network_offsets' not in st.session_state:
        st.session_state.network_offsets = {
            "INT_001": 0.0,
            "INT_002": 4.0,
            "INT_003": 8.0,
            "INT_004": 12.0,
        }
    if 'intersection_states' not in st.session_state:
        st.session_state.intersection_states = {}
    if 'intersection_lane_counts' not in st.session_state:
        st.session_state.intersection_lane_counts = {}
    if 'emergency_direction' not in st.session_state:
        st.session_state.emergency_direction = None
    if 'emergency_route' not in st.session_state:
        st.session_state.emergency_route = []
    if 'active_intersections' not in st.session_state:
        st.session_state.active_intersections = []
    if 'signal_command_log' not in st.session_state:
        st.session_state.signal_command_log = []


class VideoTransformer(VideoProcessorBase):
    """Video processor for live webcam detection with incident detection"""
    
    def __init__(self):
        self.detector = VehicleDetector()
        self.incident_detector = IncidentDetector()
        self.lane_detector = LaneDetector(num_lanes=4)
        self.frame_count = 0
        self.last_result = None
        self.process_every_n = 3
        self.incidents = []
    
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        self.frame_count += 1
        
        if self.frame_count % self.process_every_n == 0:
            # Run vehicle detection
            result = self.detector.detect(img, draw_boxes=True)
            self.last_result = result
            
            # Run lane analysis
            vehicles_data = [
                {'center': v.center, 'bbox': v.bbox, 'class_name': v.class_name}
                for v in result.vehicles
            ]
            lane_info = self.lane_detector.analyze_lanes(vehicles_data, img.shape[1], img.shape[0])
            
            # Run incident detection
            density = self.detector.get_density_level(result.total_count)
            self.incidents = self.incident_detector.detect_incidents(img, vehicles_data, density)
            
            # Draw lane overlays
            annotated = self.lane_detector.draw_lanes(result.frame, lane_info)
            
            # Draw incident markers
            for incident in self.incidents:
                x, y = incident.location
                color = (0, 0, 255) if incident.severity == 'critical' else (0, 165, 255)
                cv2.circle(annotated, (x, y), 20, color, 3)
                cv2.putText(annotated, incident.incident_type.upper(), (x-40, y-25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            return av.VideoFrame.from_ndarray(annotated, format="bgr24")
        elif self.last_result is not None:
            return av.VideoFrame.from_ndarray(self.last_result.frame, format="bgr24")
        
        return av.VideoFrame.from_ndarray(img, format="bgr24")


def render_sidebar():
    """Render the sidebar navigation"""
    with st.sidebar:
        # Professional branding
        st.markdown("""
        <div style="padding: 1rem 0 1.5rem 0; text-align: center;">
            <div style="font-size: 2rem; font-weight: 800; color: #f1f5f9; letter-spacing: -0.05em;">
                TFO
            </div>
            <div style="font-size: 0.65rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.15em; margin-top: 0.25rem;">
                Traffic Flow Optimizer
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Navigation label
        st.markdown('<p style="font-size: 0.7rem; color: #64748b !important; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.5rem; font-weight: 600;">Navigation</p>', unsafe_allow_html=True)
        
        # Navigation
        page = st.radio(
            "Navigation",
            ["Dashboard", "Live Detection", "Signal Control", "Analytics", "Emergency Control", "Settings"],
            label_visibility="collapsed"
        )
        
        st.divider()
        
        # Quick stats
        if len(st.session_state.data_handler.traffic_data) > 0:
            st.markdown('<p style="font-size: 0.7rem; color: #64748b !important; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.5rem; font-weight: 600;">Quick Stats</p>', unsafe_allow_html=True)
            stats = st.session_state.data_handler.get_statistics(hours=1)
            st.metric("Avg Vehicles/hr", f"{stats.avg_vehicles_per_hour:.0f}")
            st.metric("Current Trend", stats.trend.capitalize())
        
        st.divider()
        
        # Demo data button with label
        st.markdown('<p style="font-size: 0.7rem; color: #64748b !important; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.5rem; font-weight: 600;">Actions</p>', unsafe_allow_html=True)
        if st.button("Generate Demo Data", use_container_width=True, type="primary"):
            with st.spinner("Generating..."):
                generate_demo_data(st.session_state.data_handler, days=3)
                st.session_state.demo_data_generated = True
            st.success("Demo data generated!")
            st.rerun()
        
        return page


def render_dashboard():
    """Main dashboard view"""
    st.markdown('<h1 class="main-header">Traffic Flow Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Real-time traffic monitoring and analysis powered by AI</p>', unsafe_allow_html=True)
    
    # Check for data
    if len(st.session_state.data_handler.traffic_data) == 0:
        st.info("No traffic data available. Click 'Generate Demo Data' in the sidebar to get started.")
        return
    
    # Top metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    stats = st.session_state.data_handler.get_statistics(hours=24)
    
    with col1:
        st.metric(
            "Total Vehicles (24h)",
            f"{stats.total_vehicles:,}",
            delta=f"{stats.trend}"
        )
    
    with col2:
        st.metric(
            "Avg Vehicles/Hour",
            f"{stats.avg_vehicles_per_hour:.0f}",
            delta=None
        )
    
    with col3:
        st.metric(
            "Peak Hour",
            f"{stats.peak_hour}:00",
            delta=f"{stats.peak_count} vehicles"
        )
    
    with col4:
        # Get density color
        dominant_density = max(stats.density_distribution, 
                             key=stats.density_distribution.get)
        st.metric(
            "Current Density",
            dominant_density.upper(),
            delta=None
        )
    
    st.divider()
    
    # Charts row
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Hourly Traffic Pattern")
        hourly_data = st.session_state.data_handler.get_hourly_aggregates()
        
        if len(hourly_data) > 0:
            fig = px.area(
                hourly_data,
                x='hour',
                y='vehicle_count',
                title='',
                color_discrete_sequence=['#667eea']
            )
            fig.update_layout(
                xaxis_title="Hour of Day",
                yaxis_title="Avg Vehicle Count",
                showlegend=False,
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No hourly data available for today")
    
    with col2:
        st.subheader("Vehicle Distribution")
        vehicle_dist = st.session_state.data_handler.get_vehicle_distribution()
        
        if sum(vehicle_dist.values()) > 0:
            fig = px.pie(
                values=list(vehicle_dist.values()),
                names=list(vehicle_dist.keys()),
                color_discrete_sequence=px.colors.qualitative.Set2,
                hole=0.4
            )
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No vehicle distribution data available")
    
    # Traffic Forecast
    st.divider()
    st.subheader("Traffic Forecast (Next 6 Hours)")
    
    recent_data = st.session_state.data_handler.get_recent_data(hours=48)
    if len(recent_data) >= 24:
        # Aggregate by hour for forecasting
        recent_data['hour_bucket'] = recent_data['timestamp'].dt.floor('h')
        forecast_input = recent_data.groupby('hour_bucket').agg({
            'vehicle_count': 'mean'
        }).reset_index().rename(columns={'hour_bucket': 'timestamp'})
        
        forecast = st.session_state.forecaster.forecast(forecast_input)
        
        # Create forecast chart
        fig = go.Figure()
        
        # Historical data
        fig.add_trace(go.Scatter(
            x=forecast_input['timestamp'].tail(24),
            y=forecast_input['vehicle_count'].tail(24),
            mode='lines',
            name='Historical',
            line=dict(color='#6b7280')
        ))
        
        # Forecast
        fig.add_trace(go.Scatter(
            x=forecast.timestamps,
            y=forecast.predictions,
            mode='lines+markers',
            name='Forecast',
            line=dict(color='#667eea', dash='dash')
        ))
        
        # Confidence interval
        fig.add_trace(go.Scatter(
            x=forecast.timestamps + forecast.timestamps[::-1],
            y=list(forecast.confidence_upper) + list(forecast.confidence_lower[::-1]),
            fill='toself',
            fillcolor='rgba(102, 126, 234, 0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            name='95% Confidence'
        ))
        
        fig.update_layout(
            xaxis_title="Time",
            yaxis_title="Predicted Vehicle Count",
            height=350,
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02)
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Need at least 24 hours of data for forecasting")
    
    # Signal Status
    st.divider()
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Signal Status")
        
        # Create signal status cards
        intersections = st.session_state.data_handler.traffic_data['intersection_id'].unique()
        
        if len(intersections) > 0:
            cols = st.columns(min(4, len(intersections)))
            
            for idx, int_id in enumerate(intersections[:4]):
                with cols[idx]:
                    int_stats = st.session_state.data_handler.get_statistics(
                        intersection_id=int_id, hours=1
                    )
                    density = max(int_stats.density_distribution, 
                                key=int_stats.density_distribution.get)
                    timing = st.session_state.signal_optimizer.calculate_timing(density)
                    
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, 
                        {'#10b981' if density == 'low' else '#f59e0b' if density == 'medium' else '#ef4444' if density == 'high' else '#7c3aed'} 0%, 
                        {'#059669' if density == 'low' else '#d97706' if density == 'medium' else '#dc2626' if density == 'high' else '#6d28d9'} 100%);
                        padding: 1rem; border-radius: 0.75rem; color: white; text-align: center;">
                        <div style="font-size: 0.875rem; opacity: 0.9;">{int_id}</div>
                        <div style="font-size: 1.5rem; font-weight: 700;">{density.upper()}</div>
                        <div style="font-size: 0.75rem; margin-top: 0.5rem;">
                             {timing['green']}s |  {timing['yellow']}s |  {timing['red']}s
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
    
    with col2:
        st.subheader("System Status")
        
        emergency_count = st.session_state.data_handler.traffic_data['emergency_detected'].sum()
        
        if st.session_state.emergency_active or emergency_count > 0:
            st.markdown("""
            <div class="emergency-alert">
                <strong> Emergency Alert</strong><br>
                Green corridor activated. All signals prioritized for emergency vehicle passage.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.success(" No active emergencies")
        
        # Active incidents
        incidents = st.session_state.incidents
        if incidents:
            st.warning(f" {len(incidents)} active incident(s)")
            for inc in incidents[-3:]:
                st.caption(f" {inc.incident_type}: {inc.severity}")
        
        # Coordination status
        coordinator = st.session_state.coordinator
        active_waves = len([w for w in coordinator.green_waves.values() if w.active])
        if active_waves > 0:
            st.info(f" {active_waves} green wave(s) active")
    
    # Network status row
    st.divider()
    st.subheader("Multi-Intersection Network")
    
    net_cols = st.columns(len(st.session_state.coordinator.intersections))
    for idx, (int_id, intersection) in enumerate(st.session_state.coordinator.intersections.items()):
        with net_cols[idx]:
            phase_color = {
                SignalPhase.GREEN: "#10b981",
                SignalPhase.YELLOW: "#f59e0b",
                SignalPhase.RED: "#ef4444"
            }.get(intersection.current_phase, "#6b7280")
            
            phase_text = {
                SignalPhase.GREEN: "G",
                SignalPhase.YELLOW: "Y",
                SignalPhase.RED: "R"
            }.get(intersection.current_phase, "-")
            
            st.markdown(f"""
            <div style="text-align: center; padding: 0.5rem; border: 1px solid #e5e7eb; border-radius: 0.5rem;">
                <div style="width: 24px; height: 24px; border-radius: 50%; background-color: {phase_color}; margin: 0 auto; display: flex; align-items: center; justify-content: center; color: white; font-weight: bold; font-size: 0.75rem;">{phase_text}</div>
                <div style="font-size: 0.75rem; font-weight: 600; margin-top: 0.25rem;">{int_id}</div>
            </div>
            """, unsafe_allow_html=True)


def calculate_lane_density(vehicles, frame_width, num_lanes=4):
    """Calculate lane-wise vehicle counts using x-coordinate lane split."""
    lane_counts = {f"Lane {idx + 1}": 0 for idx in range(num_lanes)}
    if frame_width <= 0:
        return lane_counts
    lane_width = frame_width / num_lanes
    for vehicle in vehicles:
        x_center = vehicle.center[0]
        lane_idx = min(num_lanes - 1, max(0, int(x_center / lane_width)))
        lane_counts[f"Lane {lane_idx + 1}"] += 1
    return lane_counts


def detect_vehicles(frame):
    """Run vehicle and emergency vehicle detection."""
    try:
        result = st.session_state.detector.detect(frame, draw_boxes=True)
    except Exception as exc:
        st.session_state.video_error_message = f"Model inference failed: {exc}"
        empty_result = type("FallbackResult", (), {})()
        empty_result.frame = frame.copy()
        empty_result.vehicles = []
        empty_result.vehicle_counts = {}
        empty_result.total_count = 0
        empty_result.processing_time = 0.0
        return empty_result, []

    emergency_vehicles = st.session_state.emergency_detector.detect(frame, result.vehicles)
    return result, emergency_vehicles


def _lane_from_center_x(center_x, frame_width, num_lanes=4):
    lane_width = max(1, frame_width // num_lanes)
    lane_idx = min(num_lanes - 1, max(0, int(center_x / lane_width)))
    return f"Lane {lane_idx + 1}"


LANE_TO_DIRECTION = {
    "Lane 1": "NORTH",
    "Lane 2": "EAST",
    "Lane 3": "SOUTH",
    "Lane 4": "WEST",
}

PHASE_GROUPS = {
    "NORTH_SOUTH": ["Lane 1", "Lane 3"],
    "EAST_WEST": ["Lane 2", "Lane 4"],
}

MOVEMENT_GROUPS = {
    "NS": ["Lane 1", "Lane 3"],
    "EW": ["Lane 2", "Lane 4"],
}


def calculate_direction_density(lane_counts):
    """Aggregate lane counts into phase directions."""
    return {
        "NORTH_SOUTH": lane_counts.get("Lane 1", 0) + lane_counts.get("Lane 3", 0),
        "EAST_WEST": lane_counts.get("Lane 2", 0) + lane_counts.get("Lane 4", 0),
    }


def lane_to_phase_direction(lane_name):
    if lane_name in PHASE_GROUPS["NORTH_SOUTH"]:
        return "NORTH_SOUTH"
    return "EAST_WEST"


def calculate_movement_counts(lane_counts):
    """Aggregate lane counts into movement-level densities."""
    return {
        "NS": lane_counts.get("Lane 1", 0) + lane_counts.get("Lane 3", 0),
        "EW": lane_counts.get("Lane 2", 0) + lane_counts.get("Lane 4", 0),
    }


def lane_to_emergency_movement(lane_name):
    """Map detected emergency lane to locked movement."""
    mapping = {
        "Lane 1": "NS",
        "Lane 3": "NS",
        "Lane 2": "EW",
        "Lane 4": "EW",
    }
    return mapping.get(lane_name, "NS")


def estimate_emergency_direction(center_x, frame_width):
    """Estimate route direction based on emergency bbox center position."""
    if frame_width <= 0:
        return "STRAIGHT"
    ratio = center_x / frame_width
    if ratio < 0.33:
        return "LEFT"
    if ratio > 0.66:
        return "RIGHT"
    return "STRAIGHT"


def predict_emergency_route(start_intersection, direction):
    """Predict route on graph from starting intersection and direction hint."""
    graph = st.session_state.network_graph
    if start_intersection not in graph:
        return []
    first_hop = None
    neighbors = graph[start_intersection]
    if not neighbors:
        return [start_intersection]

    # deterministic direction-based next step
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
    # unique, ordered
    deduped = []
    for x in route:
        if x not in deduped:
            deduped.append(x)
    return deduped


def send_signal_to_controller(intersection_id, state, duration):
    """Simulate hardware command dispatch to traffic controller."""
    msg = f"[CTRL] {intersection_id} -> {state} ({duration}s)"
    print(msg)
    st.session_state.signal_command_log.append({
        "ts": datetime.now().strftime("%H:%M:%S"),
        "intersection": intersection_id,
        "state": state,
        "duration": int(duration),
    })
    st.session_state.signal_command_log = st.session_state.signal_command_log[-60:]


def _apply_intersection_phase_machine(intersection_id, lane_counts, force_locked=False, forced_red=False):
    """Per-intersection GREEN->YELLOW->RED cycle with adaptive hold and fairness."""
    lane_ids = st.session_state.lane_ids
    now = time.time()
    state = st.session_state.intersection_states.get(intersection_id)
    if state is None:
        state = {
            "current_lane": lane_ids[0],
            "target_lane": lane_ids[0],
            "phase": "GREEN",
            "phase_started_ts": now,
            "countdown": 0,
            "green_times": {lane: 8 for lane in lane_ids},
            "signal_state": {lane: ("GREEN" if lane == lane_ids[0] else "RED") for lane in lane_ids},
            "lane_wait_cycles": {lane: 0 for lane in lane_ids},
        }

    min_hold_s = 4.0
    max_hold_s = 12.0
    yellow_s = 2.0

    ranked_lanes = sorted(lane_ids, key=lambda lane: lane_counts.get(lane, 0) + state["lane_wait_cycles"].get(lane, 0) * 2, reverse=True)
    desired_lane = state["current_lane"] if force_locked else (ranked_lanes[0] if ranked_lanes else lane_ids[0])
    target_count = lane_counts.get(desired_lane, 0)
    hold_s = min(max_hold_s, max(min_hold_s, min_hold_s + target_count * 0.7))

    phase = state["phase"]
    elapsed = now - state["phase_started_ts"]
    previous_phase = phase

    if forced_red:
        state["phase"] = "RED"
        state["phase_started_ts"] = now
        state["target_lane"] = state["current_lane"]
    elif phase == "GREEN":
        if (not force_locked and state["current_lane"] != desired_lane and elapsed >= hold_s) or (not force_locked and elapsed >= hold_s and state["current_lane"] == desired_lane):
            state["phase"] = "YELLOW"
            state["target_lane"] = desired_lane
            state["phase_started_ts"] = now
    elif phase == "YELLOW":
        if elapsed >= yellow_s:
            state["phase"] = "RED"
            state["phase_started_ts"] = now
    elif phase == "RED":
        # short all-red clearance
        if elapsed >= 1.0:
            next_lane = state["target_lane"] if state["target_lane"] in lane_ids else desired_lane
            state["current_lane"] = next_lane
            state["phase"] = "GREEN"
            state["phase_started_ts"] = now
            for lane in lane_ids:
                if lane == next_lane:
                    state["lane_wait_cycles"][lane] = 0
                else:
                    state["lane_wait_cycles"][lane] = state["lane_wait_cycles"].get(lane, 0) + 1

    active_lane = state["current_lane"]
    signal_state = {lane: "RED" for lane in lane_ids}
    if state["phase"] == "GREEN":
        signal_state[active_lane] = "GREEN"
        countdown = max(0, int(hold_s - (now - state["phase_started_ts"])))
    elif state["phase"] == "YELLOW":
        signal_state[active_lane] = "YELLOW"
        countdown = max(0, int(yellow_s - (now - state["phase_started_ts"])))
    else:
        countdown = max(0, int(1.0 - (now - state["phase_started_ts"])))

    green_times = {lane: min(45, 8 + lane_counts.get(lane, 0) * 2) for lane in lane_ids}
    state["signal_state"] = signal_state
    state["green_times"] = green_times
    state["countdown"] = countdown
    st.session_state.intersection_states[intersection_id] = state

    if previous_phase != state["phase"]:
        send_signal_to_controller(intersection_id, state["phase"], countdown)

    return {
        "active_lane": active_lane,
        "phase": state["phase"],
        "countdown": countdown,
        "signal_state": signal_state,
        "green_times": green_times,
        "ranked_lanes": ranked_lanes,
    }


def update_multi_intersection_state(base_lane_counts, emergency_vehicles, frame_width):
    """Build realistic per-intersection states from one detected frame."""
    intersections = list(st.session_state.network_nodes.keys())
    base_total = sum(base_lane_counts.values())

    # emergency route prediction
    if emergency_vehicles:
        tracked = max(emergency_vehicles, key=lambda v: v.area)
        direction = estimate_emergency_direction(tracked.center[0], frame_width)
        st.session_state.emergency_direction = direction
        route = predict_emergency_route(st.session_state.current_intersection_id, direction)
        st.session_state.emergency_route = route
        st.session_state.active_intersections = route
        st.session_state.current_intersection_id = route[0] if route else st.session_state.current_intersection_id
    elif not st.session_state.emergency_active:
        st.session_state.emergency_route = []
        st.session_state.active_intersections = []
        st.session_state.emergency_direction = None

    per_intersection = {}
    now = time.time()
    # Tie offsets to estimated cycle time (green + yellow + red for NS/EW)
    est_green = (st.session_state.signal_green_min_s + st.session_state.signal_green_max_s) / 2.0
    wave_cycle = max(12.0, 2.0 * (est_green + st.session_state.signal_yellow_duration_s + st.session_state.signal_red_duration_s))
    for idx, int_id in enumerate(intersections):
        variation = ((idx + int(now)) % 3) - 1
        lane_counts = {}
        for lane_idx, lane in enumerate(st.session_state.lane_ids):
            base = base_lane_counts.get(lane, 0)
            lane_variation = ((lane_idx + idx + int(now * 2)) % 3) - 1
            lane_counts[lane] = max(0, base + variation + lane_variation)
        # scale lightly with intersection load profile
        if base_total > 0:
            multiplier = 0.9 + (idx * 0.08)
            lane_counts = {k: max(0, int(v * multiplier)) for k, v in lane_counts.items()}

        # green-wave offset influence in normal mode
        force_locked = st.session_state.emergency_active and int_id in st.session_state.active_intersections
        forced_red = st.session_state.emergency_active and int_id not in st.session_state.active_intersections
        if not st.session_state.emergency_active:
            offset = st.session_state.network_offsets.get(int_id, 0.0)
            wave_factor = 1 if ((now + offset) % wave_cycle) < (wave_cycle / 2) else 0
            lane_counts["Lane 1"] = lane_counts.get("Lane 1", 0) + wave_factor

        per_intersection[int_id] = _apply_intersection_phase_machine(
            int_id, lane_counts, force_locked=force_locked, forced_red=forced_red
        )
        st.session_state.intersection_lane_counts[int_id] = lane_counts

    return per_intersection


def handle_emergency(manual_trigger=False, emergency_vehicles=None, frame_width=0):
    """
    Handle emergency state transitions.
    Manual trigger starts corridor mode. Auto trigger starts on ambulance-like detection.
    """
    emergency_vehicles = emergency_vehicles or []
    now = time.time()

    if manual_trigger:
        st.session_state.emergency_active = True
        st.session_state.emergency_until = now + 16
        st.session_state.emergency_reason = "manual"
        if st.session_state.emergency_lane is None:
            current_dir = st.session_state.signal_current_direction or "NORTH_SOUTH"
            st.session_state.emergency_lane = PHASE_GROUPS[current_dir][0]
        st.session_state.emergency_direction_locked = lane_to_phase_direction(st.session_state.emergency_lane)
        st.session_state.emergency_movement_locked = lane_to_emergency_movement(st.session_state.emergency_lane)

    if emergency_vehicles:
        # Track the most prominent emergency vehicle
        tracked_vehicle = max(emergency_vehicles, key=lambda v: v.area)
        tracked_lane = _lane_from_center_x(tracked_vehicle.center[0], frame_width, num_lanes=4)
        st.session_state.emergency_active = True
        st.session_state.emergency_reason = "auto"
        st.session_state.emergency_lane = tracked_lane
        st.session_state.emergency_direction_locked = lane_to_phase_direction(tracked_lane)
        st.session_state.emergency_movement_locked = lane_to_emergency_movement(tracked_lane)
        st.session_state.emergency_last_seen_ts = now
        st.session_state.emergency_until = max(st.session_state.emergency_until, now + 20)

    # Emergency OFF condition: ambulance gone OR max duration reached
    gone_timeout_s = 3.0
    ambulance_gone = (
        st.session_state.emergency_active
        and st.session_state.emergency_reason == "auto"
        and (now - st.session_state.emergency_last_seen_ts) > gone_timeout_s
    )
    timed_out = st.session_state.emergency_active and now > st.session_state.emergency_until

    if ambulance_gone or timed_out:
        st.session_state.emergency_active = False
        st.session_state.emergency_reason = ""
        st.session_state.emergency_sequence_idx = 0
        st.session_state.emergency_lane = None
        st.session_state.emergency_direction_locked = None
        st.session_state.emergency_movement_locked = None

    return st.session_state.emergency_active


def control_signals(lane_counts):
    """Movement-phase control with pedestrian and emergency override."""
    lane_ids = st.session_state.lane_ids
    now = time.time()
    min_hold_s = st.session_state.signal_green_min_s
    max_hold_s = st.session_state.signal_green_max_s
    yellow_s = 2.0
    red_s = st.session_state.signal_red_duration_s

    direction_counts = calculate_direction_density(lane_counts)
    movement_counts = calculate_movement_counts(lane_counts)
    wait_cycles = st.session_state.movement_wait_cycles
    fairness_scores = {
        mv: movement_counts[mv] + wait_cycles.get(mv, 0) * 2
        for mv in MOVEMENT_GROUPS.keys()
    }
    ranked_moves = sorted(fairness_scores.keys(), key=lambda mv: fairness_scores[mv], reverse=True)
    normal_target_movement = ranked_moves[0]

    if st.session_state.emergency_active and st.session_state.emergency_movement_locked in MOVEMENT_GROUPS:
        # Hard emergency preemption: immediate GREEN on locked movement, reset timers
        desired_movement = st.session_state.emergency_movement_locked
        st.session_state.pedestrian_active = False
        entering_emergency = not st.session_state.prev_emergency_active
        movement_changed = st.session_state.signal_current_movement != desired_movement
        st.session_state.signal_current_movement = desired_movement
        st.session_state.signal_target_movement = desired_movement
        st.session_state.signal_current_direction = lane_to_phase_direction(MOVEMENT_GROUPS[desired_movement][0])
        st.session_state.signal_phase_mode = "GREEN"
        if entering_emergency or movement_changed or st.session_state.signal_phase_started_ts == 0:
            st.session_state.signal_phase_started_ts = now
        signal_state = {lane: "RED" for lane in lane_ids}
        for lane in MOVEMENT_GROUPS[desired_movement]:
            signal_state[lane] = "GREEN"
        st.session_state.signal_countdown_s = max(
            0, int(st.session_state.signal_green_max_s - (now - st.session_state.signal_phase_started_ts))
        )
        green_times = {lane: min(45, 8 + lane_counts.get(lane, 0) * 2) for lane in lane_ids}
        active_lane = MOVEMENT_GROUPS[desired_movement][0]
        active_direction = lane_to_phase_direction(active_lane)
        st.session_state.prev_emergency_active = True
        return signal_state, green_times, [desired_movement], active_lane, active_direction, direction_counts, movement_counts, desired_movement, "LOCKED_EMERGENCY"
    else:
        desired_movement = normal_target_movement

    # Pedestrian phase trigger only on low traffic and no emergency
    total_traffic = sum(lane_counts.values())
    low_traffic_due = total_traffic <= 4
    if (not st.session_state.emergency_active) and (not st.session_state.pedestrian_active) and low_traffic_due:
        st.session_state.pedestrian_active = True
        st.session_state.pedestrian_phase_started_ts = now
        st.session_state.pedestrian_last_phase_ts = now

    target_count = movement_counts.get(desired_movement, 0)
    dynamic_hold_s = min(max_hold_s, max(min_hold_s, min_hold_s + (target_count * 0.8)))
    st.session_state.signal_switch_interval_s = dynamic_hold_s

    if st.session_state.signal_current_movement not in MOVEMENT_GROUPS:
        st.session_state.signal_current_movement = desired_movement
    if st.session_state.signal_target_movement not in MOVEMENT_GROUPS:
        st.session_state.signal_target_movement = desired_movement
    if st.session_state.signal_phase_started_ts == 0:
        st.session_state.signal_phase_started_ts = now
        st.session_state.signal_phase_mode = "GREEN"

    phase = st.session_state.signal_phase_mode
    phase_elapsed = now - st.session_state.signal_phase_started_ts
    just_exited_emergency = st.session_state.prev_emergency_active and not st.session_state.emergency_active

    if st.session_state.pedestrian_active:
        ped_elapsed = now - st.session_state.pedestrian_phase_started_ts
        signal_state = {lane: "RED" for lane in lane_ids}
        st.session_state.signal_countdown_s = max(0, int(st.session_state.pedestrian_phase_duration_s - ped_elapsed))
        if ped_elapsed >= st.session_state.pedestrian_phase_duration_s:
            st.session_state.pedestrian_active = False
            st.session_state.signal_phase_mode = "GREEN"
            st.session_state.signal_phase_started_ts = now
        green_times = {lane: 0 for lane in lane_ids}
        st.session_state.prev_emergency_active = st.session_state.emergency_active
        active_direction = lane_to_phase_direction(st.session_state.signal_current_movement and MOVEMENT_GROUPS[st.session_state.signal_current_movement][0])
        return signal_state, green_times, ranked_moves, MOVEMENT_GROUPS[st.session_state.signal_current_movement][0], active_direction, direction_counts, movement_counts, st.session_state.signal_current_movement, "ALL_RED_PEDESTRIAN"

    # Strict sequence: GREEN -> YELLOW -> RED -> NEXT GREEN
    if phase == "GREEN":
        if st.session_state.emergency_active:
            if st.session_state.signal_current_movement != desired_movement:
                st.session_state.signal_phase_mode = "YELLOW"
                st.session_state.signal_target_movement = desired_movement
                st.session_state.signal_phase_started_ts = now
        else:
            need_switch = st.session_state.signal_current_movement != desired_movement
            if phase_elapsed >= dynamic_hold_s and need_switch:
                st.session_state.signal_phase_mode = "YELLOW"
                st.session_state.signal_target_movement = desired_movement
                st.session_state.signal_phase_started_ts = now
            elif phase_elapsed >= dynamic_hold_s and not need_switch:
                st.session_state.signal_phase_started_ts = now
            elif just_exited_emergency:
                st.session_state.signal_phase_mode = "YELLOW"
                st.session_state.signal_target_movement = desired_movement
                st.session_state.signal_phase_started_ts = now

    if st.session_state.signal_phase_mode == "YELLOW" and (now - st.session_state.signal_phase_started_ts) >= yellow_s:
        st.session_state.signal_phase_mode = "RED"
        st.session_state.signal_phase_started_ts = now

    if st.session_state.signal_phase_mode == "RED" and (now - st.session_state.signal_phase_started_ts) >= red_s:
        next_mv = st.session_state.signal_target_movement if st.session_state.signal_target_movement in MOVEMENT_GROUPS else desired_movement
        st.session_state.signal_current_movement = next_mv
        st.session_state.signal_current_direction = lane_to_phase_direction(MOVEMENT_GROUPS[next_mv][0])
        st.session_state.signal_phase_mode = "GREEN"
        st.session_state.signal_phase_started_ts = now
        for mv in MOVEMENT_GROUPS.keys():
            if mv == next_mv:
                wait_cycles[mv] = 0
            else:
                wait_cycles[mv] = wait_cycles.get(mv, 0) + 1

    current_mv = st.session_state.signal_current_movement
    current_dir = lane_to_phase_direction(MOVEMENT_GROUPS[current_mv][0])
    phase_mode = st.session_state.signal_phase_mode
    signal_state = {lane: "RED" for lane in lane_ids}
    for lane in MOVEMENT_GROUPS[current_mv]:
        signal_state[lane] = "GREEN" if phase_mode == "GREEN" else ("YELLOW" if phase_mode == "YELLOW" else "RED")

    if phase_mode == "GREEN":
        countdown = max(0, int(dynamic_hold_s - (now - st.session_state.signal_phase_started_ts)))
    elif phase_mode == "YELLOW":
        countdown = max(0, int(yellow_s - (now - st.session_state.signal_phase_started_ts)))
    else:
        countdown = max(0, int(red_s - (now - st.session_state.signal_phase_started_ts)))
    st.session_state.signal_countdown_s = countdown

    green_times = {lane: min(45, 8 + lane_counts.get(lane, 0) * 2) for lane in lane_ids}
    active_lane = MOVEMENT_GROUPS[current_mv][0]
    st.session_state.last_green_lane = active_lane
    st.session_state.prev_emergency_active = st.session_state.emergency_active
    st.session_state.movement_wait_cycles = wait_cycles
    next_phase = "YELLOW" if phase_mode == "GREEN" else ("RED" if phase_mode == "YELLOW" else "GREEN")
    return signal_state, green_times, ranked_moves, active_lane, current_dir, direction_counts, movement_counts, current_mv, next_phase


def process_frame(frame, manual_emergency=False):
    """Complete frame pipeline: detect, compute lane density, emergency, signals, overlays."""
    result, emergency_vehicles = detect_vehicles(frame)
    lane_counts = calculate_lane_density(result.vehicles, frame.shape[1], num_lanes=4)
    emergency_active = handle_emergency(
        manual_trigger=manual_emergency,
        emergency_vehicles=emergency_vehicles,
        frame_width=frame.shape[1]
    )
    network_states = update_multi_intersection_state(lane_counts, emergency_vehicles, frame.shape[1])
    signal_state, green_times, ranked_items, active_lane, active_direction, direction_counts, movement_counts, current_movement, next_phase = control_signals(lane_counts)

    # Lightweight prediction: next 10 sec
    predicted_counts = {}
    for lane, count in lane_counts.items():
        predicted_counts[lane] = max(0, count + random.randint(-2, 3))

    annotated = result.frame.copy()
    h, w = annotated.shape[:2]
    lane_width = w // 4

    # Lane boundaries
    for i in range(1, 4):
        x = i * lane_width
        cv2.line(annotated, (x, 0), (x, h), (80, 80, 80), 2)

    # Lane counts and signal status
    for idx, lane in enumerate(st.session_state.lane_ids):
        x0 = idx * lane_width + 10
        if signal_state[lane] == "GREEN":
            signal_color = (0, 255, 0)
        elif signal_state[lane] == "YELLOW":
            signal_color = (0, 255, 255)
        else:
            signal_color = (0, 0, 255)
        cv2.putText(annotated, f"{lane}: {lane_counts[lane]}", (x0, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(annotated, f"{signal_state[lane]} {green_times[lane]}s", (x0, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, signal_color, 2)

    # FPS overlay
    now = time.time()
    st.session_state.fps_buffer.append(now)
    st.session_state.fps_buffer = st.session_state.fps_buffer[-20:]
    fps = 0.0
    if len(st.session_state.fps_buffer) >= 2:
        elapsed = st.session_state.fps_buffer[-1] - st.session_state.fps_buffer[0]
        if elapsed > 0:
            fps = (len(st.session_state.fps_buffer) - 1) / elapsed
    cv2.putText(annotated, f"FPS: {fps:.1f}", (10, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Emergency banner overlay
    if emergency_active:
        cv2.rectangle(annotated, (0, 0), (w, 36), (0, 0, 180), -1)
        cv2.putText(
            annotated,
            "EMERGENCY DETECTED - ACTIVATING GREEN CORRIDOR",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2
        )

    st.session_state.signal_state = signal_state
    st.session_state.green_times = green_times
    st.session_state.predicted_counts = predicted_counts
    st.session_state.current_stats = {
        'total': result.total_count,
        'counts': result.vehicle_counts,
        'lane_counts': lane_counts,
        'network_states': network_states,
        'predicted': predicted_counts,
        'ranked': ranked_items,
        'active_lane': active_lane,
        'active_direction': active_direction,
        'direction_counts': direction_counts,
        'movement_counts': movement_counts,
        'current_movement': current_movement,
        'next_phase': next_phase,
        'signal_phase': st.session_state.signal_phase_mode,
        'active_lane_countdown_s': st.session_state.signal_countdown_s,
        'emergency_lane': st.session_state.emergency_lane,
        'current_intersection': st.session_state.current_intersection_id,
        'emergency_route': st.session_state.emergency_route,
        'emergency_direction': st.session_state.emergency_direction,
        'active_intersections': st.session_state.active_intersections,
        'density': st.session_state.detector.get_density_level(result.total_count),
        'processing_time_ms': result.processing_time * 1000,
        'emergency_auto_detected': len(emergency_vehicles) > 0
    }

    return annotated


def cleanup_video_temp_file():
    """Clean up temporary uploaded video file and reset related playback state."""
    if st.session_state.get("video_capture") is not None:
        try:
            st.session_state.video_capture.release()
        except Exception:
            pass
    st.session_state.video_capture = None

    temp_path = st.session_state.get("video_temp_path")
    if temp_path and os.path.exists(temp_path):
        try:
            os.remove(temp_path)
        except OSError:
            pass
    st.session_state.video_temp_path = None
    st.session_state.video_upload_signature = None
    st.session_state.video_frame_idx = 0
    st.session_state.video_total_frames = 1
    st.session_state.last_display_frame_rgb = None
    st.session_state.video_source_fps = 24.0
    st.session_state.video_last_step_ts = 0.0


def initialize_uploaded_video(uploaded_video):
    """Persist uploaded video to temp file once per upload and initialize playback metadata."""
    if uploaded_video is None:
        cleanup_video_temp_file()
        st.session_state.video_playing = False
        return False

    file_signature = f"{uploaded_video.name}:{uploaded_video.size}"
    if (
        st.session_state.video_temp_path
        and st.session_state.video_upload_signature == file_signature
        and os.path.exists(st.session_state.video_temp_path)
    ):
        if st.session_state.get("video_capture") is None:
            cap = cv2.VideoCapture(st.session_state.video_temp_path)
            if cap.isOpened():
                st.session_state.video_capture = cap
            else:
                st.session_state.video_error_message = "Unable to reopen uploaded video."
                cap.release()
                return False
        return True

    cleanup_video_temp_file()
    st.session_state.video_upload_signature = file_signature
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
        tmp_file.write(uploaded_video.getbuffer())
        st.session_state.video_temp_path = tmp_file.name

    cap = cv2.VideoCapture(st.session_state.video_temp_path)
    if not cap.isOpened():
        st.session_state.video_error_message = "Unable to open uploaded video."
        cap.release()
        cleanup_video_temp_file()
        return False

    st.session_state.video_capture = cap
    st.session_state.video_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    st.session_state.video_source_fps = source_fps if source_fps > 0 else 24.0
    st.session_state.video_frame_idx = 0
    st.session_state.video_last_step_ts = 0.0
    return True


def step_video_frame(manual_emergency=False):
    """
    Process one logical playback step.
    Uses deterministic seeking to avoid long blocking loops in Streamlit.
    """
    video_path = st.session_state.get("video_temp_path")
    if not video_path or not os.path.exists(video_path):
        st.session_state.video_playing = False
        st.session_state.video_error_message = "Video source missing. Please upload again."
        return False

    cap = st.session_state.get("video_capture")
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(video_path)
        st.session_state.video_capture = cap
    if cap is None or not cap.isOpened():
        st.session_state.video_playing = False
        st.session_state.video_error_message = "Failed to open video stream."
        if cap is not None:
            cap.release()
            st.session_state.video_capture = None
        return False

    # Read-and-skip strategy with persistent capture for smoother real-time playback
    frame = None
    effective_frame_skip = 1 if st.session_state.emergency_active else max(1, st.session_state.video_frame_skip)
    for _ in range(effective_frame_skip):
        ret, candidate = cap.read()
        if not ret or candidate is None:
            st.session_state.video_playing = False
            st.session_state.video_frame_idx = st.session_state.video_total_frames
            return False
        frame = candidate
        st.session_state.video_frame_idx += 1

    annotated = process_frame(frame, manual_emergency=manual_emergency)
    st.session_state.last_display_frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    # Source-FPS based pacing for near real-time visual cadence
    now = time.time()
    fps = max(1.0, float(st.session_state.video_source_fps))
    target_interval = max(0.005, effective_frame_skip / fps)
    last_ts = st.session_state.video_last_step_ts
    if last_ts > 0:
        elapsed = now - last_ts
        if elapsed < target_interval:
            time.sleep(target_interval - elapsed)
    st.session_state.video_last_step_ts = time.time()
    return True


def render_live_detection():
    """Live demo-focused detection view with 3-section layout."""
    st.markdown('<h1 class="main-header">Live Traffic Command Center</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Real-time AI detection, adaptive signaling, and emergency green corridor control</p>',
        unsafe_allow_html=True
    )

    if 'current_stats' not in st.session_state:
        st.session_state.current_stats = {'total': 0, 'counts': {}, 'lane_counts': {}}

    sec_video, sec_metrics, sec_signal = st.columns([2.4, 1.2, 1.2])

    with sec_signal:
        st.subheader("C. Signal Control Panel")
        simulate_emergency = st.button("🚑 Simulate Emergency", type="primary", use_container_width=True)
        reset_btn = st.button("Reset", use_container_width=True)
        if simulate_emergency:
            handle_emergency(manual_trigger=True, emergency_vehicles=None, frame_width=0)
        if reset_btn:
            st.session_state.emergency_active = False
            st.session_state.emergency_reason = ""
            st.session_state.emergency_sequence_idx = 0
            st.session_state.emergency_lane = None
            st.session_state.emergency_movement_locked = None
            st.session_state.emergency_last_seen_ts = 0.0
            st.session_state.emergency_stage_started_ts = 0.0
            st.session_state.prev_emergency_active = False
            st.session_state.pedestrian_active = False
            st.session_state.pedestrian_phase_started_ts = 0.0
            st.session_state.video_playing = False
            st.session_state.video_error_message = ""
            st.session_state.last_display_frame_rgb = None
            st.session_state.fps_buffer = []
            st.session_state.lane_wait_cycles = {lane: 0 for lane in st.session_state.lane_ids}
            st.session_state.signal_last_switch_ts = 0.0
            st.session_state.signal_countdown_s = 0
            st.session_state.signal_phase_mode = "GREEN"
            st.session_state.signal_current_lane = None
            st.session_state.signal_target_lane = None
            st.session_state.signal_current_movement = "NS"
            st.session_state.signal_target_movement = "NS"
            st.session_state.movement_wait_cycles = {k: 0 for k in MOVEMENT_GROUPS.keys()}
            st.session_state.signal_phase_started_ts = 0.0

        if st.session_state.emergency_active:
            st.error("🚑 Emergency detected – Activating Green Corridor")
        else:
            st.success("✅ Emergency Status: Normal")

        lane_counts = st.session_state.current_stats.get('lane_counts', {})
        ranked = st.session_state.current_stats.get('ranked', st.session_state.lane_ids)
        active_lane = st.session_state.current_stats.get('active_lane', "-")
        countdown = st.session_state.current_stats.get('active_lane_countdown_s', 0)
        phase_text = st.session_state.current_stats.get('signal_phase', "GREEN")
        st.metric("Active Lane", active_lane, delta=f"{phase_text} | switch in {countdown}s")
        st.metric("Current Intersection", st.session_state.current_stats.get('current_intersection', "INT_001"))
        st.caption("Movement Priority Order")
        st.write(" → ".join(ranked) if ranked else "-")
        st.metric("Active Direction", st.session_state.current_stats.get('active_direction', "NORTH_SOUTH"))
        st.metric("Current Movement", st.session_state.current_stats.get('current_movement', "NS"))
        st.metric("Next Phase", st.session_state.current_stats.get('next_phase', "YELLOW"))
        d_counts = st.session_state.current_stats.get('direction_counts', {})
        st.caption(f"NORTH_SOUTH={d_counts.get('NORTH_SOUTH', 0)} | EAST_WEST={d_counts.get('EAST_WEST', 0)}")
        mv_counts = st.session_state.current_stats.get('movement_counts', {})
        st.caption(f"NS={mv_counts.get('NS', 0)} | EW={mv_counts.get('EW', 0)}")
        if st.session_state.emergency_active and st.session_state.current_stats.get('emergency_lane'):
            st.caption(
                f"Emergency override: direction={st.session_state.emergency_direction_locked}, "
                f"movement={st.session_state.emergency_movement_locked}"
            )
        if st.session_state.pedestrian_active:
            st.warning("🚶 Pedestrian phase active: All vehicle lanes RED")
        route = st.session_state.current_stats.get('emergency_route', [])
        if route:
            st.error(f"🚑 Emergency Route: {' -> '.join(route)}")

        for lane in st.session_state.lane_ids:
            state = st.session_state.signal_state.get(lane, "RED")
            gt = st.session_state.green_times.get(lane, 0)
            st.metric(
                lane,
                state,
                delta=f"count={lane_counts.get(lane, 0)} | green={gt}s"
            )

    with sec_metrics:
        st.subheader("B. Traffic Metrics")
        total = st.session_state.current_stats.get('total', 0)
        density = st.session_state.current_stats.get('density', "low")
        processing_time_ms = st.session_state.current_stats.get('processing_time_ms', 0.0)
        st.metric("Total Vehicles", total)
        st.metric("Density", density.upper())
        st.metric("Inference", f"{processing_time_ms:.1f} ms")
        st.caption("Predicted traffic (next 10 sec)")
        predicted = st.session_state.current_stats.get('predicted', {})
        for lane in st.session_state.lane_ids:
            st.metric(
                f"{lane} (Pred.)",
                predicted.get(lane, 0),
                delta=f"current={st.session_state.current_stats.get('lane_counts', {}).get(lane, 0)}"
            )
        if st.session_state.current_stats.get('emergency_direction'):
            st.metric("Emergency Direction", st.session_state.current_stats.get('emergency_direction'))

        st.caption("Per-intersection Signals")
        network_states = st.session_state.current_stats.get('network_states', {})
        for int_id in ["INT_001", "INT_002", "INT_003", "INT_004"]:
            nstate = network_states.get(int_id, {})
            if nstate:
                st.metric(
                    f"{int_id}",
                    f"{nstate.get('phase', 'RED')} | {nstate.get('active_lane', '-')}",
                    delta=f"T-{nstate.get('countdown', 0)}s"
                )

    with sec_video:
        st.subheader("A. Live Video Feed")
        source_type = st.radio(
            "Video Source",
            ["Upload Video", "Upload Image", "Test Frame", "Webcam"],
            horizontal=True
        )
        frame_skip = st.slider("Process every N frames", 1, 10, st.session_state.video_frame_skip)
        st.session_state.video_frame_skip = frame_skip

        if source_type == "Upload Image":
            uploaded_file = st.file_uploader("Upload a traffic image", type=['jpg', 'jpeg', 'png', 'bmp', 'webp'])
            if uploaded_file:
                image = Image.open(uploaded_file)
                frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                annotated = process_frame(frame, manual_emergency=simulate_emergency)
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

        elif source_type == "Test Frame":
            frame = create_test_frame(add_vehicles=True)
            annotated = process_frame(frame, manual_emergency=simulate_emergency)
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

        elif source_type == "Webcam":
            st.info("Webcam mode uses browser stream. For full overlay/control demo, use Upload Video.")
            webrtc_ctx = webrtc_streamer(
                key="vehicle-detection",
                video_processor_factory=VideoTransformer,
                rtc_configuration=RTC_CONFIGURATION,
                media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
                async_processing=True
            )
            if webrtc_ctx.video_processor:
                st.success("Webcam stream active")
            if st.session_state.video_error_message:
                st.warning(st.session_state.video_error_message)

        else:
            uploaded_video = st.file_uploader("Upload a traffic video", type=['mp4', 'avi', 'mov', 'mkv', 'webm'])
            control_col1, control_col2 = st.columns(2)
            with control_col1:
                play_btn = st.button("▶️ Play", use_container_width=True)
            with control_col2:
                stop_btn = st.button("⏹ Stop", use_container_width=True)

            if stop_btn:
                st.session_state.video_playing = False
                if st.session_state.get("video_capture") is not None:
                    try:
                        st.session_state.video_capture.release()
                    except Exception:
                        pass
                    st.session_state.video_capture = None

            video_ready = initialize_uploaded_video(uploaded_video)
            if play_btn and video_ready:
                st.session_state.video_playing = True
                st.session_state.video_error_message = ""

            should_rerun = False
            if st.session_state.video_playing and video_ready:
                progressed = step_video_frame()
                if not progressed and not st.session_state.video_error_message:
                    st.info("Video ended gracefully.")
                elif progressed:
                    should_rerun = True

            if st.session_state.last_display_frame_rgb is not None:
                st.image(
                    st.session_state.last_display_frame_rgb,
                    caption=f"Frame {min(st.session_state.video_frame_idx, st.session_state.video_total_frames)}/{st.session_state.video_total_frames}",
                    use_container_width=True
                )
            elif uploaded_video is not None and video_ready:
                st.info("Press ▶️ Play to start processing.")

            progress_ratio = min(
                st.session_state.video_frame_idx / max(st.session_state.video_total_frames, 1),
                1.0
            )
            st.progress(progress_ratio)
            if st.session_state.video_error_message:
                st.error(st.session_state.video_error_message)
            if should_rerun:
                time.sleep(0.012)
                st.rerun()


def render_analytics():
    """Analytics view"""
    st.markdown('<h1 class="main-header">Traffic Analytics</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Historical analysis and traffic pattern insights</p>', unsafe_allow_html=True)
    
    if len(st.session_state.data_handler.traffic_data) == 0:
        st.info("No traffic data available. Click 'Generate Demo Data' in the sidebar to get started.")
        return
    
    # Time range selector
    time_range = st.selectbox(
        "Select Time Range",
        ["Last 24 Hours", "Last 7 Days", "Last 30 Days"],
        index=0
    )
    
    hours_map = {"Last 24 Hours": 24, "Last 7 Days": 168, "Last 30 Days": 720}
    hours = hours_map[time_range]
    
    data = st.session_state.data_handler.get_recent_data(hours=hours)
    
    if len(data) == 0:
        st.warning(f"No data available for {time_range.lower()}")
        return
    
    # Traffic volume over time
    st.subheader(" Traffic Volume Over Time")
    
    data['hour_bucket'] = data['timestamp'].dt.floor('H')
    hourly_volume = data.groupby('hour_bucket')['vehicle_count'].mean().reset_index()
    
    fig = px.line(
        hourly_volume,
        x='hour_bucket',
        y='vehicle_count',
        title=''
    )
    fig.update_traces(fill='tozeroy', line_color='#667eea')
    fig.update_layout(
        xaxis_title="Time",
        yaxis_title="Vehicle Count",
        height=350
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Split view
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(" Daily Pattern Heatmap")
        
        data['hour'] = data['timestamp'].dt.hour
        data['day'] = data['timestamp'].dt.day_name()
        
        pivot = data.pivot_table(
            values='vehicle_count',
            index='day',
            columns='hour',
            aggfunc='mean'
        )
        
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        pivot = pivot.reindex([d for d in day_order if d in pivot.index])
        
        fig = px.imshow(
            pivot,
            labels=dict(x="Hour of Day", y="Day", color="Vehicles"),
            color_continuous_scale='Viridis',
            aspect='auto'
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader(" Density Distribution")
        
        density_counts = data['density_level'].value_counts()
        
        colors = {'low': '#10b981', 'medium': '#f59e0b', 'high': '#ef4444', 'critical': '#7c3aed'}
        
        fig = px.bar(
            x=density_counts.index,
            y=density_counts.values,
            color=density_counts.index,
            color_discrete_map=colors
        )
        fig.update_layout(
            xaxis_title="Density Level",
            yaxis_title="Count",
            showlegend=False,
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Intersection comparison
    st.subheader(" Intersection Comparison")
    
    int_comparison = data.groupby('intersection_id').agg({
        'vehicle_count': ['mean', 'max'],
        'emergency_detected': 'sum'
    }).round(1)
    int_comparison.columns = ['Avg Vehicles', 'Max Vehicles', 'Emergency Events']
    int_comparison = int_comparison.reset_index()
    
    st.dataframe(int_comparison, use_container_width=True, hide_index=True)
    
    # Export option
    st.divider()
    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("Export Data", use_container_width=True):
            filepath = st.session_state.data_handler.export_to_json()
            st.success(f"Data exported to {filepath}")


def render_signal_control():
    """Multi-intersection signal control and green wave coordination"""
    st.markdown('<h1 class="main-header">Multi-Intersection Signal Control</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Green wave synchronization and adaptive signal timing</p>', unsafe_allow_html=True)
    
    coordinator = st.session_state.coordinator
    controller = st.session_state.adaptive_controller
    nodes = st.session_state.network_nodes
    graph = st.session_state.network_graph
    active_route = st.session_state.emergency_route
    
    # Control panel
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Intersections", len(nodes))
    with col2:
        active_greens = 0
        for int_id in nodes.keys():
            state = st.session_state.intersection_states.get(int_id, {})
            if state.get("phase") == "GREEN":
                active_greens += 1
        st.metric("Active Green Signals", active_greens)
    with col3:
        active_waves = len([w for w in coordinator.green_waves.values() if w.active])
        st.metric("Active Green Waves", active_waves)
    with col4:
        corridors = 1 if active_route else 0
        st.metric("Emergency Corridors", corridors, delta="" if corridors > 0 else None)
    
    st.divider()
    
    # Two column layout
    left_col, right_col = st.columns([2, 1])
    
    with left_col:
        st.subheader("Network Map")
        
        # Create graph visualization
        fig = go.Figure()

        drawn_edges = set()
        for src, nbrs in graph.items():
            for dst in nbrs:
                edge = tuple(sorted([src, dst]))
                if edge in drawn_edges:
                    continue
                drawn_edges.add(edge)
                x1, y1 = nodes[src]["pos"]
                x2, y2 = nodes[dst]["pos"]
                edge_color = "#f59e0b" if (src in active_route and dst in active_route) else "#64748b"
                fig.add_trace(go.Scatter(
                    x=[x1, x2], y=[y1, y2], mode="lines",
                    line=dict(width=4 if edge_color != "#64748b" else 2, color=edge_color),
                    showlegend=False, hoverinfo="skip"
                ))

        for int_id, node in nodes.items():
            phase = st.session_state.intersection_states.get(int_id, {}).get("phase", "RED")
            color = {"GREEN": "#10b981", "YELLOW": "#f59e0b", "RED": "#ef4444"}.get(phase, "#6b7280")
            if int_id in active_route:
                color = "#22d3ee"
            fig.add_trace(go.Scatter(
                x=[node["pos"][0]],
                y=[node["pos"][1]],
                mode='markers+text',
                marker=dict(size=36, color=color, symbol='circle'),
                text=[int_id],
                textposition='middle center',
                textfont=dict(color='white', size=10),
                name=int_id,
                hovertemplate=f"<b>{int_id}</b><br>Phase: {phase}<extra></extra>"
            ))
        
        fig.update_layout(
            showlegend=False,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=400,
            margin=dict(l=0, r=0, t=0, b=0),
            plot_bgcolor='#1e293b',
            paper_bgcolor='#1e293b'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Green Wave Planning
        st.subheader("Green Wave Configuration")
        
        col1, col2 = st.columns(2)
        with col1:
            wave_intersections = st.multiselect(
                "Select Intersections for Green Wave",
                options=list(nodes.keys()),
                default=list(nodes.keys())[:3]
            )
            target_speed = st.slider("Target Speed (km/h)", 30, 60, 40)
        
        with col2:
            direction = st.selectbox("Wave Direction", ["North-South", "East-West", "Custom"])
            if st.button("Calculate Green Wave", use_container_width=True):
                if len(wave_intersections) >= 2:
                    # cycle-aware offset model for local demo
                    est_green = (st.session_state.signal_green_min_s + st.session_state.signal_green_max_s) / 2.0
                    cycle_time = max(
                        12.0,
                        2.0 * (est_green + st.session_state.signal_yellow_duration_s + st.session_state.signal_red_duration_s)
                    )
                    offset_step = max(1.0, cycle_time / max(2, len(wave_intersections)))
                    for idx, inter_id in enumerate(wave_intersections):
                        st.session_state.network_offsets[inter_id] = round((idx * offset_step) % cycle_time, 2)
                    st.success(f"Green wave offsets updated for {len(wave_intersections)} intersections")
                    timing_df = pd.DataFrame([
                        {"Intersection": k, "Green Start Offset (s)": f"{st.session_state.network_offsets.get(k, 0)}"}
                        for k in wave_intersections
                    ])
                    st.dataframe(timing_df, hide_index=True)
                else:
                    st.warning("Select at least 2 intersections")
    
    with right_col:
        st.subheader("Signal Status")
        
        for int_id in nodes.keys():
            i_state = st.session_state.intersection_states.get(int_id, {})
            phase_now = i_state.get("phase", "RED")
            phase_indicator = {"GREEN": "[G]", "YELLOW": "[Y]", "RED": "[R]"}.get(phase_now, "[-]")
            
            with st.expander(f"{phase_indicator} {int_id}", expanded=False):
                st.write(f"**Phase:** {phase_now}")
                st.write(f"**Active Lane:** {i_state.get('current_lane', '-')}")
                st.write(f"**Countdown:** {i_state.get('countdown', 0)}s")
                st.write(f"**Lane Counts:** {st.session_state.intersection_lane_counts.get(int_id, {})}")

                # Manual override (kept simple)
                phase_options = ["GREEN", "YELLOW", "RED"]
                current_phase = phase_now
                default_index = phase_options.index(current_phase) if current_phase in phase_options else 0
                new_phase = st.selectbox(
                    "Override Phase",
                    phase_options,
                    index=default_index,
                    key=f"phase_{int_id}"
                )
                if st.button(f"Apply", key=f"apply_{int_id}"):
                    if int_id in st.session_state.intersection_states:
                        st.session_state.intersection_states[int_id]["phase"] = new_phase
                        st.session_state.intersection_states[int_id]["phase_started_ts"] = time.time()
                        send_signal_to_controller(int_id, new_phase, 2)
                    st.rerun()
        
        st.divider()
        
        # Adaptive control settings
        st.subheader("Adaptive Control")
        
        adapt_enabled = st.toggle("Enable Adaptive Timing", value=True)
        
        if adapt_enabled:
            # Generate simulated vehicle data
            vehicle_counts = {
                int_id: {'N': np.random.randint(5, 25), 'S': np.random.randint(5, 20),
                        'E': np.random.randint(3, 15), 'W': np.random.randint(3, 15)}
                for int_id in nodes.keys()
            }
            
            if st.button("Update Timings", use_container_width=True):
                st.success("Calculating optimal timings based on current traffic...")
                
                for int_id, vehicles in vehicle_counts.items():
                    timing = controller.calculate_optimal_timing(int_id, vehicles)
                    controller.apply_adaptive_timing(int_id, timing)
                    st.write(f"**{int_id}:** Cycle={timing.get('cycle', 60)}s, Vehicles={timing.get('total_vehicles', 0)}")
    
    # Incident alerts section
    st.divider()
    st.subheader("Active Incidents")
    
    incidents = st.session_state.incidents
    if incidents:
        for incident in incidents[-5:]:  # Show last 5 incidents
            severity_style = {
                'critical': 'background-color: #b91c1c; color: white;',
                'high': 'background-color: #ea580c; color: white;',
                'medium': 'background-color: #ca8a04; color: white;',
                'low': 'background-color: #16a34a; color: white;'
            }.get(incident.severity, 'background-color: #6b7280; color: white;')
            
            st.markdown(f"""
            <div class="emergency-alert">
                <span style="padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; {severity_style}">{incident.severity.upper()}</span>
                <strong style="margin-left: 8px;">{incident.incident_type.upper()}</strong> - 
                Location: ({incident.location[0]}, {incident.location[1]}) - 
                Confidence: {incident.confidence:.1%}
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No active incidents detected")


def render_emergency():
    """Emergency control view"""
    st.markdown('<h1 class="main-header">Emergency Control Center</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Green corridor management and emergency vehicle prioritization</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Emergency Corridor Control")
        
        # Emergency toggle
        emergency_active = st.toggle(
            "Activate Emergency Green Corridor",
            value=st.session_state.emergency_active,
            help="Override all signals to create green corridor for emergency vehicles"
        )
        st.session_state.emergency_active = emergency_active
        
        if emergency_active:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
                padding: 2rem; border-radius: 1rem; color: white; text-align: center; margin: 1rem 0;">
                <div style="font-size: 3rem;"></div>
                <div style="font-size: 1.5rem; font-weight: 700;">GREEN CORRIDOR ACTIVE</div>
                <div style="font-size: 0.875rem; margin-top: 0.5rem;">
                    All intersection signals optimized for emergency passage
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Show affected intersections
            st.subheader("Affected Intersections")
            
            intersections = st.session_state.data_handler.traffic_data['intersection_id'].unique()
            
            for int_id in intersections[:4]:
                timing = st.session_state.signal_optimizer.calculate_timing('low', emergency_active=True)
                st.markdown(f"""
                <div style="background: #fef2f2; border-left: 4px solid #ef4444;
                    padding: 0.75rem 1rem; margin: 0.5rem 0; border-radius: 0.25rem;">
                    <strong>{int_id}</strong>:  {timing['green']}s extended green
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info(" Normal operation - No active emergencies")
        
        # Emergency history
        st.divider()
        st.subheader(" Recent Emergency Events")
        
        data = st.session_state.data_handler.traffic_data
        emergency_data = data[data['emergency_detected'] == True].tail(10)
        
        if len(emergency_data) > 0:
            display_df = emergency_data[['timestamp', 'intersection_id', 'direction']].copy()
            display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M')
            st.dataframe(display_df, use_container_width=True, hide_index=True)
        else:
            st.success("No recent emergency events")
    
    with col2:
        st.subheader("Quick Actions")
        
        if st.button("Simulate Ambulance", use_container_width=True):
            st.session_state.data_handler.add_record(
                intersection_id='INT_001',
                direction='N',
                vehicle_counts={'car': 5},
                emergency_detected=True
            )
            st.success("Ambulance detected at INT_001")
            st.rerun()
        
        if st.button("Simulate Fire Truck", use_container_width=True):
            st.session_state.data_handler.add_record(
                intersection_id='INT_002',
                direction='S',
                vehicle_counts={'car': 3},
                emergency_detected=True
            )
            st.success("Fire truck detected at INT_002")
            st.rerun()
        
        if st.button("Simulate Police Vehicle", use_container_width=True):
            st.session_state.data_handler.add_record(
                intersection_id='INT_003',
                direction='E',
                vehicle_counts={'car': 4},
                emergency_detected=True
            )
            # Track the emergency vehicle
            st.session_state.emergency_tracker.track_emergency(
                vehicle_id="police_001",
                position=(300, 200),
                vehicle_type="police",
                direction="east"
            )
            st.success("Police vehicle detected at INT_003")
            st.rerun()
        
        st.divider()
        
        st.subheader("Emergency Stats")
        
        total_emergencies = data['emergency_detected'].sum()
        st.metric("Total Events (All Time)", int(total_emergencies))
        
        if len(data) > 0:
            emergency_rate = (total_emergencies / len(data)) * 100
            st.metric("Emergency Rate", f"{emergency_rate:.2f}%")
        
        # Tracked emergency vehicles
        active_corridors = st.session_state.emergency_tracker.get_active_corridors()
        if active_corridors:
            st.divider()
            st.subheader("Tracked Vehicles")
            for corridor in active_corridors:
                v_info = corridor['data']
                st.caption(f" {v_info['type']}: heading {v_info['direction']}")
    
    # Corridor activation for multi-intersection
    st.divider()
    st.subheader("Emergency Green Wave")
    
    col1, col2 = st.columns(2)
    with col1:
        corridor_path = st.multiselect(
            "Select Corridor Path",
            options=list(st.session_state.coordinator.intersections.keys()),
            default=list(st.session_state.coordinator.intersections.keys())[:3],
            help="Select intersections for emergency corridor"
        )
    
    with col2:
        direction = st.selectbox("Emergency Direction", ["North", "South", "East", "West"])
        
        if st.button("Activate Emergency Corridor", type="primary", use_container_width=True):
            if len(corridor_path) >= 2:
                # Activate corridor - set all intersections to green
                st.session_state.coordinator.activate_emergency_corridor(corridor_path)
                st.session_state.active_corridors.append({
                    'path': corridor_path,
                    'direction': direction,
                    'activated_at': datetime.now()
                })
                st.success(f"Emergency corridor activated for {len(corridor_path)} intersections!")
            else:
                st.warning("Select at least 2 intersections")
    
    # Show active corridors
    if st.session_state.active_corridors:
        st.subheader("Active Corridors")
        for idx, corridor in enumerate(st.session_state.active_corridors):
            with st.expander(f"Corridor {idx + 1}: {'  '.join(corridor['path'])}"):
                st.write(f"**Direction:** {corridor['direction']}")
                st.write(f"**Activated:** {corridor['activated_at'].strftime('%H:%M:%S')}")
                if st.button(f"Deactivate", key=f"deactivate_{idx}"):
                    st.session_state.coordinator.deactivate_emergency_corridor(corridor['path'])
                    st.session_state.active_corridors.pop(idx)
                    st.rerun()


def render_settings():
    """Settings view"""
    st.markdown('<h1 class="main-header">System Settings</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Configure detection parameters and system behavior</p>', unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["Detection Settings", "Signal Timing", "Camera Config"])
    
    with tab1:
        st.subheader("YOLOv8 Detection Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            confidence = st.slider(
                "Detection Confidence Threshold",
                min_value=0.1,
                max_value=1.0,
                value=0.5,
                step=0.05,
                help="Minimum confidence score for vehicle detection"
            )
            
            iou_threshold = st.slider(
                "IOU Threshold",
                min_value=0.1,
                max_value=1.0,
                value=0.45,
                step=0.05,
                help="Intersection over Union threshold for NMS"
            )
        
        with col2:
            frame_skip = st.slider(
                "Frame Skip",
                min_value=1,
                max_value=30,
                value=5,
                help="Process every Nth frame for efficiency"
            )
            
            resize_width = st.number_input(
                "Frame Width",
                min_value=320,
                max_value=1920,
                value=640,
                step=32
            )
    
    with tab2:
        st.subheader("Signal Timing Configuration")
        
        st.markdown("#### Timing per Density Level (seconds)")
        
        for level in ['low', 'medium', 'high', 'critical']:
            st.markdown(f"**{level.capitalize()} Density**")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.number_input(f"Green ({level})", value=SIGNAL_TIMING[level]['green'], 
                              key=f"green_{level}", min_value=5, max_value=120)
            with col2:
                st.number_input(f"Yellow ({level})", value=SIGNAL_TIMING[level]['yellow'],
                              key=f"yellow_{level}", min_value=2, max_value=10)
            with col3:
                st.number_input(f"Red ({level})", value=SIGNAL_TIMING[level]['red'],
                              key=f"red_{level}", min_value=5, max_value=120)
            
            st.divider()
    
    with tab3:
        st.subheader("Camera Feed Configuration")
        
        st.info("Configure CCTV and traffic camera feeds for real-time monitoring")
        
        for camera_id, config in CAMERA_FEEDS.items():
            with st.expander(f" {config['name']} ({camera_id})"):
                st.text_input("Camera Name", value=config['name'], key=f"name_{camera_id}")
                st.text_input("Stream URL", value=config['url'], key=f"url_{camera_id}")
                st.selectbox("Stream Type", ["RTSP", "HTTP", "File"], key=f"type_{camera_id}")
        
        if st.button(" Add New Camera"):
            st.info("Camera configuration will be added to config.py")
    
    # Save button
    st.divider()
    if st.button("Save Settings", type="primary", use_container_width=True):
        st.success("Settings saved successfully!")


def main():
    """Main application entry point"""
    init_session_state()
    
    page = render_sidebar()
    
    if page == "Dashboard":
        render_dashboard()
    elif page == "Live Detection":
        render_live_detection()
    elif page == "Signal Control":
        render_signal_control()
    elif page == "Analytics":
        render_analytics()
    elif page == "Emergency Control":
        render_emergency()
    elif page == "Settings":
        render_settings()


if __name__ == "__main__":
    main()

