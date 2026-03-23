"""
AI-Driven Traffic Flow Optimizer & Emergency Green Corridor System
Main Streamlit Dashboard Application
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from datetime import datetime
import time
import cv2
import os
import tempfile
from PIL import Image
import av

# WebRTC for live webcam
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

# Import custom modules
from config import (
    CAMERA_FEEDS,
    SIGNAL_TIMING,
    MOVEMENT_GROUPS,
    LANE_DIRECTION_MAP,
)
from models.vehicle_detection import VehicleDetector, EmergencyVehicleDetector
from models.traffic_forecasting import TrafficForecaster
from models.incident_detection import IncidentDetector, LaneDetector, EmergencyVehicleTracker
from models.signal_coordination import (
    create_demo_network,
    AdaptiveSignalController, SignalPhase
)
from utils.data_handler import TrafficDataHandler, SignalOptimizer, generate_demo_data
from utils.video_processor import create_test_frame
from detection import DetectionService
from decision import TrafficDecisionEngine
from controller import TrafficController, run_pipeline, TrafficState

# RTC Configuration for WebRTC
RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)
DEBUG = True

# Set Plotly default template to dark
pio.templates.default = "plotly_dark"

# Page configuration
st.set_page_config(
    page_title="VisionFlow - AI Traffic Optimizer",
    page_icon="🚦",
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

    /* Emergency pulse animation */
    @keyframes pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.8; transform: scale(1.02); }
    }
    @keyframes flash-border {
        0%, 100% { border-color: #dc2626; }
        50% { border-color: #fca5a5; }
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
def init_session_state():
    """
    Initialize session state variables.

    SIMPLIFIED ARCHITECTURE:
    - UI state: video, display, demo data
    - Core services: detector, forecaster, controller
    - Traffic state: managed by TrafficController.ensure_state()

    Most traffic logic state is now managed by controller.ensure_state()
    to avoid duplication and keep this function focused on UI concerns.
    """
    # ==================== CORE SERVICES ====================
    # These must be initialized first as other components depend on them
    if 'detector' not in st.session_state:
        st.session_state.detector = VehicleDetector()
    if 'emergency_detector' not in st.session_state:
        st.session_state.emergency_detector = EmergencyVehicleDetector()
    if 'forecaster' not in st.session_state:
        st.session_state.forecaster = TrafficForecaster()
    if 'data_handler' not in st.session_state:
        st.session_state.data_handler = TrafficDataHandler()
    if 'signal_optimizer' not in st.session_state:
        st.session_state.signal_optimizer = SignalOptimizer()

    # ==================== PIPELINE SERVICES ====================
    # Main processing pipeline: detection -> decision -> controller
    if 'detection_service' not in st.session_state:
        st.session_state.detection_service = DetectionService(
            st.session_state.detector,
            st.session_state.emergency_detector
        )
    if 'decision_engine' not in st.session_state:
        st.session_state.decision_engine = TrafficDecisionEngine()
    if 'traffic_controller' not in st.session_state:
        st.session_state.traffic_controller = TrafficController(st.session_state.decision_engine)
    if 'traffic_state' not in st.session_state:
        st.session_state.traffic_state = TrafficState()

    # ==================== MULTI-INTERSECTION ====================
    if 'coordinator' not in st.session_state:
        st.session_state.coordinator = create_demo_network()
    if 'adaptive_controller' not in st.session_state:
        st.session_state.adaptive_controller = AdaptiveSignalController(st.session_state.coordinator)
    if 'incident_detector' not in st.session_state:
        st.session_state.incident_detector = IncidentDetector()
    if 'lane_detector' not in st.session_state:
        st.session_state.lane_detector = LaneDetector(num_lanes=4)
    if 'emergency_tracker' not in st.session_state:
        st.session_state.emergency_tracker = EmergencyVehicleTracker()

    # ==================== UI STATE ====================
    # Demo and display
    st.session_state.setdefault('demo_data_generated', False)
    st.session_state.setdefault('incidents', [])
    st.session_state.setdefault('active_corridors', [])
    st.session_state.setdefault('current_stats', {'total': 0, 'counts': {}, 'lane_counts': {}})
    st.session_state.setdefault('fps_buffer', [])

    # Video playback state
    st.session_state.setdefault('video_playing', False)
    st.session_state.setdefault('video_temp_path', None)
    st.session_state.setdefault('video_upload_signature', None)
    st.session_state.setdefault('video_frame_idx', 0)
    st.session_state.setdefault('video_total_frames', 1)
    st.session_state.setdefault('video_frame_skip', 2)
    st.session_state.setdefault('video_error_message', "")
    st.session_state.setdefault('last_display_frame_rgb', None)
    st.session_state.setdefault('video_capture', None)
    st.session_state.setdefault('video_source_fps', 24.0)
    st.session_state.setdefault('video_last_step_ts', 0.0)

    # Signal timing config (for settings page)
    st.session_state.setdefault('signal_green_min_s', 5.0)
    st.session_state.setdefault('signal_green_max_s', 25.0)
    st.session_state.setdefault('signal_yellow_duration_s', 2.5)
    st.session_state.setdefault('signal_red_duration_s', 1.0)

    # Initialize all traffic state via controller (fills in any missing values)
    # This handles: lane_ids, signal_state, green_times, phases, emergency, pedestrian, etc.
    st.session_state.traffic_controller.ensure_state(st.session_state)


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
                VisionFlow
            </div>
            <div style="font-size: 0.6rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.1em; margin-top: 0.25rem;">
                AI Traffic Optimizer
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
    st.markdown('<h1 class="main-header">VisionFlow Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Real-time traffic monitoring and AI-powered analysis</p>', unsafe_allow_html=True)
    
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


def process_frame(frame, manual_emergency=False):
    """
    Process video frame through complete pipeline and render overlays.

    VIDEO OVERLAY RENDERING APPROACH:
    ===================================
    Clean, uncluttered visualization designed for command-center readability:

    1. DIRECTION INDICATORS (Bottom of frame)
       - Letters only: N (North), E (East), S (South), W (West)
       - No arrows or symbols
       - Magenta background for clear visibility
       - Purpose: Show which lane is which direction

    2. TRAFFIC SIGNAL CIRCLES (Top of frame, per lane)
       - GREEN circle: Movement allowed, vehicles flow
       - YELLOW circle: Prepare to stop, transition phase
       - RED circle: Stop, not allowed to proceed
       - Colors match international standards
       - Large enough to see from distance

    3. LANE BOUNDARIES (Vertical lines)
       - Subtle dual-line glow effect (not distracting)
       - Separates the 4 approach directions
       - Dark gray for low-contrast, professional look

    4. VEHICLE COUNTS & SIGNAL STATE (Under each signal)
       - Lane name and vehicle count
       - Current signal state + time remaining
       - Example: "Lane 1 (5 vehicles) | GREEN: 8s"

    5. COUNTDOWN TIMER (Bottom-right corner)
       - Shows remaining time for current signal state
       - Updates every second
       - Color matches signal state (green/yellow/red text)

    6. AMBULANCE DETECTION (Bright red highlights when detected)
       - Thick red bounding box around ambulance
       - Label: "AMBULANCE {confidence}%"
       - Flashing sirens (red + blue circles)
       - Override indicator if YOLO said "truck" but we detected ambulance
       - Purpose: Immediate visual alert of emergency vehicle

    7. EMERGENCY BANNER (Full-width flashing banner at top)
       - Triggers when emergency mode active
       - "EMERGENCY MODE ACTIVE - GREEN CORRIDOR" in large white text
       - Flashing red background (matches ambulance urgency)
       - Animated siren icons left/right
       - Sub-text: ambulance lane + confidence percentage

    8. FPS COUNTER (Bottom-left corner)
       - Real-time frames-per-second
       - Performance monitoring for ops team

    DESIGN PHILOSOPHY:
    - Prioritize clarity over decoration
    - Use color coding (green/yellow/red) universally
    - No text/label overlap or duplication
    - Emergency mode is visually distinct (flashing, red)
    - Operators can quickly understand intersection state at a glance
    """
    # Step 1-4 pipeline (detection -> decision -> controller) happens in one place.
    try:
        pipeline = run_pipeline(frame, st.session_state, manual_emergency=manual_emergency)
        result = pipeline["result"]
        lane_counts = pipeline["lane_counts"]
        emergency_vehicles = pipeline["emergency_vehicles"]
        signal_output = pipeline["signal_output"]
        traffic_state = pipeline["traffic_state"]
        emergency_active = traffic_state.emergency_active
        network_states = traffic_state.network_states
        signal_state = traffic_state.signal_state
        predicted_counts = pipeline["predicted_counts"]
        green_times = signal_output["green_times"]
        ranked_items = signal_output["ranked"]
        active_lane = signal_output["active_lane"]
        active_direction = signal_output["active_direction"]
        direction_counts = signal_output["direction_counts"]
        movement_counts = signal_output["movement_counts"]
        current_movement = signal_output["current_movement"]
        next_phase = signal_output["next_phase"]
    except Exception as exc:
        st.session_state.video_error_message = f"Pipeline failed: {exc}"
        annotated = frame.copy()
        cv2.putText(
            annotated,
            "Pipeline error - check configuration/logs",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )
        return annotated

    annotated = result.frame.copy()
    h, w = annotated.shape[:2]
    lane_width = w // 4

    # Draw direction indicator at bottom of each lane (letters only, no arrows)
    # Uses LANE_DIRECTION_MAP from config for consistency
    for idx, lane in enumerate(st.session_state.lane_ids):
        x_center = idx * lane_width + lane_width // 2
        lane_info = LANE_DIRECTION_MAP.get(lane, {"direction": "UNKNOWN"})
        direction_short = lane_info["direction"][0]  # First letter: N, E, S, W

        # Position at bottom of frame
        dir_y = h - 55

        # Background circle for direction letter
        cv2.circle(annotated, (x_center, dir_y), 18, (30, 30, 30), -1)
        cv2.circle(annotated, (x_center, dir_y), 18, (80, 80, 80), 2)

        # Direction letter - centered
        (text_w, text_h), _ = cv2.getTextSize(direction_short, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.putText(annotated, direction_short,
                    (x_center - text_w // 2, dir_y + text_h // 2 - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Draw AMBULANCE overlays for detected emergency vehicles
    # This OVERRIDES YOLO labels - even if YOLO said "truck", we show "AMBULANCE"
    for ev in emergency_vehicles:
        x1, y1, x2, y2 = ev.bbox
        confidence = getattr(ev, 'ambulance_confidence', 0.5)
        is_override = getattr(ev, 'is_ambulance_override', False)
        original_class = getattr(ev, 'original_class', '')

        # Thick red bounding box for ambulance
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 4)
        # Inner glow effect
        cv2.rectangle(annotated, (x1+2, y1+2), (x2-2, y2-2), (0, 0, 200), 2)

        # Ambulance label with confidence - PROMINENT
        label = f"AMBULANCE {confidence:.0%}"
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(annotated, (x1, y1 - label_h - 14), (x1 + label_w + 14, y1), (0, 0, 255), -1)
        cv2.putText(annotated, label, (x1 + 7, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Show override indicator if YOLO said something else
        if is_override and original_class:
            override_text = f"(was: {original_class})"
            cv2.putText(annotated, override_text, (x1, y2 + 18),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 100), 1)

        # Flashing siren lights
        flash = int(time.time() * 5) % 2
        cv2.circle(annotated, (x2 - 18, y1 + 18), 12, (0, 0, 255) if flash else (100, 100, 255), -1)
        cv2.circle(annotated, (x2 - 42, y1 + 18), 12, (255, 0, 0) if not flash else (255, 100, 100), -1)

    # Lane boundaries with glow
    for i in range(1, 4):
        x = i * lane_width
        cv2.line(annotated, (x, 0), (x, h), (60, 60, 60), 3)
        cv2.line(annotated, (x, 0), (x, h), (100, 100, 100), 1)

    # Traffic light indicators (circles) at top of each lane
    signal_y = 70 if emergency_active else 55
    for idx, lane in enumerate(st.session_state.lane_ids):
        x_center = idx * lane_width + lane_width // 2
        state = signal_state[lane]

        # Draw traffic light background
        cv2.rectangle(annotated, (x_center - 25, signal_y - 25), (x_center + 25, signal_y + 25), (30, 30, 30), -1)
        cv2.rectangle(annotated, (x_center - 25, signal_y - 25), (x_center + 25, signal_y + 25), (80, 80, 80), 2)

        # Draw signal circle
        if state == "GREEN":
            cv2.circle(annotated, (x_center, signal_y), 18, (0, 255, 0), -1)
            cv2.circle(annotated, (x_center, signal_y), 20, (0, 200, 0), 2)
        elif state == "YELLOW":
            cv2.circle(annotated, (x_center, signal_y), 18, (0, 255, 255), -1)
            cv2.circle(annotated, (x_center, signal_y), 20, (0, 200, 200), 2)
        else:
            cv2.circle(annotated, (x_center, signal_y), 18, (0, 0, 255), -1)
            cv2.circle(annotated, (x_center, signal_y), 20, (0, 0, 200), 2)

    # Lane counts and signal info below traffic lights
    for idx, lane in enumerate(st.session_state.lane_ids):
        x0 = idx * lane_width + 8
        text_y = signal_y + 45

        # Lane label with count
        cv2.putText(annotated, f"{lane}: {lane_counts[lane]}", (x0, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # Signal state and time
        if signal_state[lane] == "GREEN":
            signal_color = (0, 255, 0)
        elif signal_state[lane] == "YELLOW":
            signal_color = (0, 255, 255)
        else:
            signal_color = (0, 0, 255)
        cv2.putText(annotated, f"{signal_state[lane]} {green_times[lane]}s", (x0, text_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, signal_color, 2)

    # Countdown timer display (prominent)
    countdown = st.session_state.get('signal_countdown_s', 0)
    phase = st.session_state.get('signal_phase_mode', 'GREEN')
    if phase == "GREEN":
        countdown_color = (0, 255, 0)
    elif phase == "YELLOW":
        countdown_color = (0, 255, 255)
    else:
        countdown_color = (0, 0, 255)

    # Draw countdown in bottom right
    countdown_text = f"{phase}: {countdown}s"
    cv2.rectangle(annotated, (w - 150, h - 45), (w - 5, h - 5), (20, 20, 20), -1)
    cv2.putText(annotated, countdown_text, (w - 145, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, countdown_color, 2)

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

    # Emergency banner overlay - BIG AND PROMINENT
    if emergency_active:
        # Flashing red banner with gradient effect
        flash = int(time.time() * 4) % 2
        banner_color = (0, 0, 240) if flash else (0, 0, 180)

        # Full-width banner
        cv2.rectangle(annotated, (0, 0), (w, 55), banner_color, -1)

        # White border
        cv2.rectangle(annotated, (0, 0), (w, 55), (255, 255, 255), 2)

        # Animated siren icons on both sides
        siren_color1 = (0, 0, 255) if flash else (255, 100, 100)
        siren_color2 = (255, 0, 0) if flash else (100, 100, 255)

        # Left siren
        cv2.circle(annotated, (25, 28), 16, (255, 255, 255), -1)
        cv2.circle(annotated, (25, 28), 12, siren_color1, -1)

        # Right siren
        cv2.circle(annotated, (w - 25, 28), 16, (255, 255, 255), -1)
        cv2.circle(annotated, (w - 25, 28), 12, siren_color2, -1)

        # Main emergency text - centered and large
        main_text = "EMERGENCY MODE ACTIVE - GREEN CORRIDOR"
        (text_w, text_h), _ = cv2.getTextSize(main_text, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
        text_x = (w - text_w) // 2
        cv2.putText(annotated, main_text, (text_x, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

        # Sub info - ambulance confidence and lane
        amb_conf = st.session_state.get("ambulance_confidence", 0)
        emg_lane = st.session_state.get("emergency_lane", "")
        if amb_conf or emg_lane:
            info_text = f"[{emg_lane}] Confidence: {amb_conf:.0%}" if amb_conf else f"[{emg_lane}]"
            cv2.putText(annotated, info_text, (55, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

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
        'emergency_auto_detected': len(emergency_vehicles) > 0,
        'ambulance_confidence': st.session_state.get('ambulance_confidence', 0.0),
        'emergency_vehicle_count': len(emergency_vehicles),
    }

    if DEBUG:
        st.caption(
            f"DEBUG | lanes={lane_counts} | dir={direction_counts} | move={current_movement} "
            f"| phase={signal_output['signal_phase']} | emergency={emergency_active}"
        )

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
    Supports video looping for continuous demo playback.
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
    # Always honor user-selected frame skip from the UI slider.
    effective_frame_skip = max(1, int(st.session_state.get("video_frame_skip", 1)))
    for _ in range(effective_frame_skip):
        ret, candidate = cap.read()
        if not ret or candidate is None:
            # Video ended - check if loop is enabled
            if st.session_state.get("video_loop_enabled", True):
                # Reset to beginning
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                st.session_state.video_frame_idx = 0
                ret, candidate = cap.read()
                if not ret or candidate is None:
                    st.session_state.video_playing = False
                    return False
            else:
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
    # Top header with system status indicator
    header_col1, header_col2 = st.columns([4, 1])
    with header_col1:
        st.markdown('<h1 class="main-header">VisionFlow Command Center</h1>', unsafe_allow_html=True)
        st.markdown(
            '<p class="sub-header">AI-Powered Traffic Flow Optimization & Emergency Response System</p>',
            unsafe_allow_html=True
        )
    with header_col2:
        # Real-time system status
        if st.session_state.get('emergency_active', False):
            st.markdown('''
            <div style="background: linear-gradient(135deg, #dc2626 0%, #991b1b 100%);
                padding: 0.75rem; border-radius: 0.5rem; text-align: center; animation: pulse 1s infinite;">
                <div style="font-size: 1.5rem;">🚨</div>
                <div style="color: white; font-weight: 700; font-size: 0.9rem;">EMERGENCY</div>
            </div>
            ''', unsafe_allow_html=True)
        else:
            st.markdown('''
            <div style="background: linear-gradient(135deg, #059669 0%, #047857 100%);
                padding: 0.75rem; border-radius: 0.5rem; text-align: center;">
                <div style="font-size: 1.5rem;">✅</div>
                <div style="color: white; font-weight: 700; font-size: 0.9rem;">NORMAL</div>
            </div>
            ''', unsafe_allow_html=True)

    st.divider()

    if 'current_stats' not in st.session_state:
        st.session_state.current_stats = {'total': 0, 'counts': {}, 'lane_counts': {}}

    sec_video, sec_metrics, sec_signal = st.columns([2.4, 1.2, 1.2])

    with sec_signal:
        st.markdown('''
        <div style="background: linear-gradient(135deg, #1e3a5f 0%, #0d2137 100%);
            padding: 0.75rem; border-radius: 0.5rem; margin-bottom: 1rem;">
            <div style="color: #60a5fa; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.1em;">Section C</div>
            <div style="color: #f1f5f9; font-size: 1.1rem; font-weight: 700;">Signal Control Panel</div>
        </div>
        ''', unsafe_allow_html=True)

        # Emergency and Reset buttons side by side
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            simulate_emergency = st.button("🚑 Emergency", type="primary", use_container_width=True, help="Simulate emergency vehicle detection")
        with btn_col2:
            reset_btn = st.button("🔄 Reset All", use_container_width=True, help="Reset all states and stop video")

        # Video loop option
        st.session_state.setdefault('video_loop_enabled', True)
        st.checkbox("🔁 Loop Video", value=True, key="video_loop_enabled", help="Auto-restart video when finished")

        if simulate_emergency:
            st.session_state.traffic_controller.handle_emergency(
                st.session_state,
                manual_trigger=True,
                emergency_vehicles=[],
                frame_width=0
            )
        if reset_btn:
            # Complete system reset
            st.session_state.emergency_active = False
            st.session_state.emergency_reason = ""
            st.session_state.emergency_sequence_idx = 0
            st.session_state.emergency_lane = None
            st.session_state.emergency_movement_locked = None
            st.session_state.emergency_direction_locked = None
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
            st.session_state.ambulance_confidence = 0.0
            st.session_state.emergency_route = []
            st.session_state.active_intersections = []
            st.session_state.current_stats = {'total': 0, 'counts': {}, 'lane_counts': {}}
            # Reset detection service tracking
            if hasattr(st.session_state, 'detection_service'):
                st.session_state.detection_service.reset_tracking()
            st.success("✅ System reset complete")
            st.rerun()

        # Emergency status display - prominent
        if st.session_state.emergency_active:
            amb_conf = st.session_state.get('ambulance_confidence', 0)
            emg_lane = st.session_state.get('emergency_lane', '')
            st.markdown(f'''
            <div style="background: linear-gradient(135deg, #dc2626 0%, #991b1b 100%);
                padding: 1rem; border-radius: 0.5rem; text-align: center; margin: 0.5rem 0;">
                <div style="font-size: 1.5rem;">🚑</div>
                <div style="color: white; font-weight: 700; font-size: 1rem;">GREEN CORRIDOR ACTIVE</div>
                <div style="color: #fca5a5; font-size: 0.8rem;">{emg_lane} | Conf: {amb_conf:.0%}</div>
            </div>
            ''', unsafe_allow_html=True)
        else:
            st.markdown('''
            <div style="background: linear-gradient(135deg, #059669 0%, #047857 100%);
                padding: 0.75rem; border-radius: 0.5rem; text-align: center; margin: 0.5rem 0;">
                <div style="color: white; font-weight: 600; font-size: 0.9rem;">✅ Normal Operations</div>
            </div>
            ''', unsafe_allow_html=True)

        # Countdown timer - PROMINENT
        countdown = st.session_state.current_stats.get('active_lane_countdown_s', 0)
        phase_text = st.session_state.current_stats.get('signal_phase', "GREEN")
        phase_colors = {"GREEN": "#22c55e", "YELLOW": "#eab308", "RED": "#ef4444"}
        st.markdown(f'''
        <div style="background: #0f172a; border: 2px solid {phase_colors.get(phase_text, "#6b7280")};
            padding: 0.75rem; border-radius: 0.5rem; text-align: center; margin: 0.5rem 0;">
            <div style="color: {phase_colors.get(phase_text, "#6b7280")}; font-size: 2rem; font-weight: 800;">{countdown}s</div>
            <div style="color: #94a3b8; font-size: 0.75rem; text-transform: uppercase;">{phase_text} Phase</div>
        </div>
        ''', unsafe_allow_html=True)

        # Active lane and movement info
        lane_counts = st.session_state.current_stats.get('lane_counts', {})
        active_lane = st.session_state.current_stats.get('active_lane', "-")
        current_movement = st.session_state.current_stats.get('current_movement', "NS")
        st.metric("Active", f"{active_lane} ({current_movement})")

        # Movement counts compact
        mv_counts = st.session_state.current_stats.get('movement_counts', {})
        ns_count = mv_counts.get('NS', 0)
        ew_count = mv_counts.get('EW', 0)
        st.markdown(f'''
        <div style="display: flex; gap: 0.5rem; margin: 0.5rem 0;">
            <div style="flex: 1; background: {'#22c55e20' if current_movement == 'NS' else '#1e293b'}; border: 1px solid {'#22c55e' if current_movement == 'NS' else '#334155'}; padding: 0.5rem; border-radius: 0.25rem; text-align: center;">
                <div style="color: {'#22c55e' if current_movement == 'NS' else '#94a3b8'}; font-weight: 700;">NS</div>
                <div style="color: #f1f5f9; font-size: 1.25rem;">{ns_count}</div>
            </div>
            <div style="flex: 1; background: {'#22c55e20' if current_movement == 'EW' else '#1e293b'}; border: 1px solid {'#22c55e' if current_movement == 'EW' else '#334155'}; padding: 0.5rem; border-radius: 0.25rem; text-align: center;">
                <div style="color: {'#22c55e' if current_movement == 'EW' else '#94a3b8'}; font-weight: 700;">EW</div>
                <div style="color: #f1f5f9; font-size: 1.25rem;">{ew_count}</div>
            </div>
        </div>
        ''', unsafe_allow_html=True)

        # Emergency route if active
        route = st.session_state.current_stats.get('emergency_route', [])
        if route:
            st.markdown(f'''
            <div style="background: #7f1d1d; padding: 0.5rem; border-radius: 0.25rem; margin: 0.5rem 0;">
                <div style="color: #fca5a5; font-size: 0.7rem;">🚑 CORRIDOR</div>
                <div style="color: white; font-weight: 600;">{' → '.join(route)}</div>
            </div>
            ''', unsafe_allow_html=True)

        # Lane signal states - compact grid
        st.markdown('''<div style="color: #94a3b8; font-size: 0.75rem; margin-top: 0.5rem;">Lane Signals</div>''', unsafe_allow_html=True)
        for lane in st.session_state.lane_ids:
            state = st.session_state.signal_state.get(lane, "RED")
            gt = st.session_state.green_times.get(lane, 0)
            count = lane_counts.get(lane, 0)
            signal_icon = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴"}.get(state, "⚪")
            st.caption(f"{signal_icon} {lane}: {count} vehicles | {gt}s")

    with sec_metrics:
        st.markdown('''
        <div style="background: linear-gradient(135deg, #1e3a5f 0%, #0d2137 100%);
            padding: 0.75rem; border-radius: 0.5rem; margin-bottom: 1rem;">
            <div style="color: #60a5fa; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.1em;">Section B</div>
            <div style="color: #f1f5f9; font-size: 1.1rem; font-weight: 700;">Traffic Metrics</div>
        </div>
        ''', unsafe_allow_html=True)
        total = st.session_state.current_stats.get('total', 0)
        density = st.session_state.current_stats.get('density', "low")
        processing_time_ms = st.session_state.current_stats.get('processing_time_ms', 0.0)

        # Key metrics in compact cards
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.metric("Vehicles", total)
        with col_m2:
            density_colors = {"low": "🟢", "medium": "🟡", "high": "🟠", "critical": "🔴"}
            st.metric("Density", f"{density_colors.get(density, '⚪')} {density.upper()}")

        st.metric("Inference", f"{processing_time_ms:.1f} ms", help="Detection processing time")

        # Prediction section with better formatting
        st.markdown('''
        <div style="background: #1e293b; padding: 0.5rem; border-radius: 0.25rem; margin: 0.5rem 0;">
            <div style="color: #60a5fa; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.05em;">
                🔮 Predicted (next 10 sec)
            </div>
        </div>
        ''', unsafe_allow_html=True)
        predicted = st.session_state.current_stats.get('predicted', {})
        lane_counts = st.session_state.current_stats.get('lane_counts', {})
        for lane in st.session_state.lane_ids:
            curr = lane_counts.get(lane, 0)
            pred = predicted.get(lane, 0)
            delta = pred - curr
            delta_str = f"+{delta}" if delta > 0 else str(delta)
            st.metric(f"{lane}", f"{pred}", delta=delta_str, delta_color="normal" if delta == 0 else ("inverse" if delta < 0 else "normal"))

        # Network status - compact
        if st.session_state.current_stats.get('emergency_direction'):
            st.markdown(f'''
            <div style="background: #7f1d1d; padding: 0.5rem; border-radius: 0.25rem; margin: 0.5rem 0;">
                <div style="color: #fca5a5; font-size: 0.7rem;">Emergency Direction</div>
                <div style="color: white; font-weight: 600;">{st.session_state.current_stats.get('emergency_direction')}</div>
            </div>
            ''', unsafe_allow_html=True)

    with sec_video:
        st.markdown('''
        <div style="background: linear-gradient(135deg, #1e3a5f 0%, #0d2137 100%);
            padding: 0.75rem; border-radius: 0.5rem; margin-bottom: 1rem;">
            <div style="color: #60a5fa; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.1em;">Section A</div>
            <div style="color: #f1f5f9; font-size: 1.1rem; font-weight: 700;">Live Video Feed</div>
        </div>
        ''', unsafe_allow_html=True)
        source_type = st.radio(
            "Video Source",
            ["Upload Video", "Upload Image", "Test Frame", "Webcam"],
            horizontal=True
        )
        st.slider("Process every N frames", 1, 10, key="video_frame_skip")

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
                loop_indicator = "🔁" if st.session_state.get("video_loop_enabled", True) else ""
                frame_idx = st.session_state.video_frame_idx % max(1, st.session_state.video_total_frames)
                if frame_idx == 0 and st.session_state.video_frame_idx > 0:
                    frame_idx = st.session_state.video_total_frames
                st.image(
                    st.session_state.last_display_frame_rgb,
                    caption=f"{loop_indicator} Frame {frame_idx}/{st.session_state.video_total_frames}",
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
            _target_speed = st.slider("Target Speed (km/h)", 30, 60, 40)

        with col2:
            _direction = st.selectbox("Wave Direction", ["North-South", "East-West", "Custom"])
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
                if st.button("Apply", key=f"apply_{int_id}"):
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
        emergency_data = data[data['emergency_detected']].tail(10)
        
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
                if st.button("Deactivate", key=f"deactivate_{idx}"):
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
            _confidence = st.slider(
                "Detection Confidence Threshold",
                min_value=0.1,
                max_value=1.0,
                value=0.5,
                step=0.05,
                help="Minimum confidence score for vehicle detection"
            )

            _iou_threshold = st.slider(
                "IOU Threshold",
                min_value=0.1,
                max_value=1.0,
                value=0.45,
                step=0.05,
                help="Intersection over Union threshold for NMS"
            )

        with col2:
            _frame_skip = st.slider(
                "Frame Skip",
                min_value=1,
                max_value=30,
                value=5,
                help="Process every Nth frame for efficiency"
            )

            _resize_width = st.number_input(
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

