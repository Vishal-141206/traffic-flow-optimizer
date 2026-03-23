# VisionFlow - Real-World Deployment Checklist

Complete this checklist to deploy VisionFlow to a real traffic intersection.

## 📋 Pre-Deployment Phase

### Hardware Requirements
- [ ] **Server/Edge Device**
  - [ ] GPU available (RTX 3060+ recommended for 4 cameras)
  - [ ] Minimum 4GB RAM per camera feed
  - [ ] SSD storage for logs/data (100GB recommended)
  - [ ] Uninterruptible Power Supply (UPS) - 30min minimum

- [ ] **Network**
  - [ ] 1Gbps Ethernet backbone
  - [ ] NTP server accessible (for camera sync)
  - [ ] Failover internet connection (4G/5G backup)
  - [ ] Ping latency <50ms to all cameras

- [ ] **Cameras**
  - [ ] 4 cameras (one per approach): North, East, South, West
  - [ ] 1080p resolution minimum
  - [ ] 15-30 FPS capability
  - [ ] IP cameras with RTSP support
  - [ ] Fixed mounts at 4-6m height

- [ ] **Signal Hardware**
  - [ ] Signal controller(s) compatible with VisionFlow
  - [ ] Support for phase control commands
  - [ ] API endpoint or V2X radio module
  - [ ] Manual override button (safety requirement)

### Software Setup
- [ ] Python 3.10+ installed
- [ ] CUDA 11.8+ (for GPU acceleration)
- [ ] All dependencies installed: `pip install -r requirements.txt`
- [ ] YOLOv8 model weights downloaded: `weights/yolov8s.pt`
- [ ] System clocks synchronized (NTP)

---

## 🎥 Camera Calibration Phase

### Camera Mounting
- [ ] North camera: Pointing south, 60° FOV, centered on north approach
- [ ] East camera: Pointing west, 60° FOV, centered on east approach
- [ ] South camera: Pointing north, 60° FOV, centered on south approach
- [ ] West camera: Pointing east, 60° FOV, centered on west approach
- [ ] All cameras at same height (±20cm tolerance)

### Lens Calibration
- [ ] Undistortion calibration file generated (if using fisheye lenses)
- [ ] Calibration images: 50+ per camera
- [ ] Verify straight lines appear straight

### Network & Sync
- [ ] All cameras synchronized to NTP server
- [ ] Time drift <100ms across all cameras
- [ ] RTSP streams tested: `ffplay rtsp://camera-ip/stream`
- [ ] Bandwidth verified: All 4 streams fit in available bandwidth

### Test Feeds
- [ ] Live feed from each camera displays in app
- [ ] Vehicle detection working (bounding boxes visible)
- [ ] Lane assignments correct (vehicles in correct quadrant)
- [ ] FPS ≥15 for normal operation

---

## 🚑 Ambulance Detection Tuning Phase

### Training Data
- [ ] Collected 50+ ambulance videos from target region
- [ ] Videos include: day, night, rain, normal traffic
- [ ] Ambulances vary: white+red, white+blue, red only
- [ ] Mix of front, side, rear views

### Parameter Tuning
- [ ] Ran `validate_classifier_robustness()` from `ambulance_classifier.py`
- [ ] Tested with local ambulance videos
- [ ] Tuning parameters if needed:
  - [ ] False positive rate <5%
  - [ ] False negative rate <10%
  - [ ] Response time <3 seconds
  - [ ] No flickering/instability

### Production Configuration
- [ ] Set `ambulance_classifier_mode="strict"` (config.py)
- [ ] `AMBULANCE_CONFIRM_FRAMES = 5` (higher reliability)
- [ ] `AMBULANCE_CONFIDENCE_THRESHOLD = 0.60` (strict mode)
- [ ] `AMBULANCE_PERSISTENCE_S = 3.0`

### Test Emergency Response
- [ ] Manual "Emergency" button tested
- [ ] Green corridor activates across all intersections
- [ ] Timer displays correctly
- [ ] Exit and countdown work as expected

---

## 🚦 Signal Controller Integration Phase

### API Endpoint Configuration
- [ ] Signal controller API endpoint: `_______________`
- [ ] Port/protocol: `_______________`
- [ ] Authentication method: `_______________`
- [ ] API credentials stored securely (environment variables)

### Command Testing
- [ ] Test GREEN signal command (N/S movement)
  - [ ] Signal changes correctly
  - [ ] Duration applies as specified
  - [ ] Vehicles move appropriately

- [ ] Test YELLOW signal command
  - [ ] Duration ~2 seconds
  - [ ] Vehicles slow down, prepare to stop

- [ ] Test RED signal command
  - [ ] Signal changes correctly
  - [ ] Vehicles stop as expected

- [ ] Test EMERGENCY signal command
  - [ ] All lanes in corridor go GREEN
  - [ ] Duration appropriate for ambulance passage
  - [ ] Emergency override takes precedence

### Failsafe Verification
- [ ] Manual override button works while VisionFlow active
- [ ] Default to fixed timing if VisionFlow disconnects
- [ ] Watchdog timer resets fixed timing if no command received (30s)

---

## 🗺️ Multi-Intersection Coordination Phase (if applicable)

### Network Setup
- [ ] Identified all intersection locations
- [ ] Mapped adjacency: which intersections are neighbors
- [ ] Determined green wave offsets (based on distance/speed)
- [ ] GPS coordinates recorded for each intersection

### Communication Layer
- [ ] Implementation chosen:
  - [ ] Simulated (for testing/demo)
  - [ ] HTTP API (to real controllers)
  - [ ] V2X (for vehicle-to-infrastructure)

### Testing Multi-Intersection
- [ ] Emergency alert propagates to neighbor intersections
- [ ] Green corridor activates in sequence
- [ ] Timing offsets correct (vehicles don't stop between intersections)
- [ ] Performance acceptable (latency <200ms)

---

## 🧪 System Testing Phase

### Individual Component Test
- [ ] Vehicle detection: 10+ test vehicles detected correctly
- [ ] Ambulance detection: 5+ ambulances triggered emergency
- [ ] Lane counting: Accurate within ±1 vehicles
- [ ] Signal control: All phases work independently
- [ ] Multi-intersection sync: Offsets apply correctly

### Integration Test
- [ ] Full pipeline: video → detection → lanes → decision → signals
- [ ] No crashes or hangs in 1-hour continuous operation
- [ ] Memory usage stable (no leaks)
- [ ] CPU/GPU utilized efficiently

### Stress Test
- [ ] **Peak traffic** (30+ vehicles per lane)
  - [ ] FPS remains ≥15
  - [ ] Lane counts accurate
  - [ ] Signals change appropriately
  - [ ] No CPU/GPU bottleneck

- [ ] **Weather conditions**
  - [ ] Rainy: Detection still works
  - [ ] Foggy: Lane assignments stable
  - [ ] Night: IR lighting or low-light detection works

- [ ] **Failure scenarios**
  - [ ] Camera disconnects: Graceful fallback
  - [ ] Signal controller unreachable: Use fixed timing
  - [ ] Emergency button while emergency active: Clean toggle

---

## 📊 Monitoring & Logging Phase

### Monitoring Setup
- [ ] Log directory configured: `logs/`
- [ ] Logging level set to `INFO` (or `DEBUG` initially)
- [ ] Rotating log files (daily, keep 30 days)
- [ ] Critical errors sent to admin email/SMS

### Metrics to Track
- [ ] FPS (target: ≥20)
- [ ] Ambulance detection count (for validation)
- [ ] Average signal wait time (should decrease with VisionFlow)
- [ ] Throughput (vehicles/hour per lane)
- [ ] Emergency response time

### Dashboard/Alerts
- [ ] Real-time metrics dashboard deployed
- [ ] Alert thresholds set:
  - [ ] FPS drops below 15
  - [ ] Signal controller unresponsive
  - [ ] Ambulance false positive rate >10%
  - [ ] System uptime <98%

---

## ✅ Go-Live Phase

### Pre-Go-Live Checklist
- [ ] All checkboxes above completed
- [ ] 48-hour stability test passed
- [ ] Operator trained on manual controls
- [ ] Maintenance plan documented
- [ ] Emergency contact list posted

### Phased Rollout
- [ ] **Phase 1**: Day-time hours only (7am-6pm)
  - [ ] Performance monitored continuously
  - [ ] Operators on-site or on-call

- [ ] **Phase 2**: Extended hours (7am-10pm) after 1 week

- [ ] **Phase 3**: 24/7 operation after 1 month

### Go-Live Day
- [ ] All systems tested one final time
- [ ] Stakeholders notified
- [ ] Operators trained and positioned
- [ ] Backup manual control ready
- [ ] Red button easily accessible

---

## 🔄 Post-Deployment Operations

### Daily
- [ ] Check logs for errors
- [ ] Verify ambulance detection working (if any passed)
- [ ] Check signal response times
- [ ] Verify FPS stable

### Weekly
- [ ] Statistical analysis: was traffic reduced?
- [ ] False positive rate: acceptable?
- [ ] System uptime: >99%?
- [ ] Any manual safety interventions needed?

### Monthly
- [ ] Ambulance detection retraining (if warranted)
- [ ] Signal timing optimization
- [ ] Hardware health check (CPU fan, storage, network)
- [ ] User feedback collection

### Quarterly
- [ ] Full system performance review
- [ ] Camera calibration refresh
- [ ] Equipment upgrades if needed

---

## 🆘 Troubleshooting Guide

### Issue: Low FPS (<15)
- [ ] Check GPU memory: `nvidia-smi`
- [ ] Reduce YOLO confidence threshold (trade accuracy for speed)
- [ ] Disable prediction model (if enabled)
- [ ] Check CPU temp: may be thermal throttling

### Issue: Poor ambulance detection
- [ ] Check camera focus and lighting
- [ ] Verify ambulances match training data color/markings
- [ ] Adjust `AMBULANCE_CONFIDENCE_THRESHOLD` (lower = more detections)
- [ ] Increase `AMBULANCE_CONFIRM_FRAMES` for stability

### Issue: False green signals
- [ ] Check vehicle detection accuracy
- [ ] Verify lane boundary calibration
- [ ] Adjust `calculate_lane_density()` thresholds
- [ ] Review decision engine priority weights

### Issue: Signal controller not responding
- [ ] Verify signal API endpoint reachable: `curl http://controller-ip:port/ping`
- [ ] Check network connectivity
- [ ] Review error logs for API errors
- [ ] Fall back to manual control

---

## 📞 Support & Escalation

**Level 1: On-Site Operator**
- Manual safety interventions
- Log collection for analysis
- Contact: _________________

**Level 2: VisionFlow Team**
- Algorithm tuning
- Model retraining
- Contact: _________________
- Email: _________________

**Level 3: Emergency Services**
- Critical safety issues
- Coordinate with traffic management
- Contact: _________________
- Emergency line: _________________

---

## 📝 Sign-Off

| Role | Name | Date | Signature |
|------|------|------|-----------|
| Site Operator | _____________ | ______ | _____________ |
| System Engineer | _____________ | ______ | _____________ |
| Traffic Manager | _____________ | ______ | _____________ |

---

**Last Updated**: March 2026
**VisionFlow Version**: 1.0
**Deployment Location**: ___________________________________
