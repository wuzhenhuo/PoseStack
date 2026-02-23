"""
Security Interpreter

Analyzes poses for security and surveillance applications.
Detects abnormal postures, falls, and suspicious behaviors.
"""

import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
import time

from interpreters.base import BaseInterpreter, InterpreterResult
from core.feature_engine import PoseFeatures
from core.action_core import ActionState, MotionState, BodyPosture
from utils.smoothing import ConfidenceAccumulator


class AlertLevel(Enum):
    """Security alert levels."""
    NORMAL = "normal"
    ATTENTION = "attention"
    WARNING = "warning"
    CRITICAL = "critical"


class SecurityEvent(Enum):
    """Types of security-relevant events."""
    NONE = "none"
    FALL_DETECTED = "fall_detected"
    RAPID_MOVEMENT = "rapid_movement"
    CROUCHING = "crouching"
    LYING_DOWN = "lying_down"
    PROLONGED_IDLE = "prolonged_idle"
    ERRATIC_BEHAVIOR = "erratic_behavior"


@dataclass
class SecurityResult(InterpreterResult):
    """Security-specific analysis result."""
    alert_level: AlertLevel = AlertLevel.NORMAL
    current_event: SecurityEvent = SecurityEvent.NONE
    activity_state: str = "normal"
    idle_duration: float = 0.0
    motion_level: float = 0.0
    posture: BodyPosture = BodyPosture.UNKNOWN
    event_history: List[Dict] = field(default_factory=list)


class SecurityInterpreter(BaseInterpreter):
    """
    Security analysis interpreter for surveillance applications.
    
    Features:
    - Fall detection with rapid COM descent tracking
    - Abnormal posture detection (crouching, lying)
    - Idle vs active state classification
    - Erratic movement detection
    - Alert generation with severity levels
    
    Design:
    Prioritizes low false-positive rates and clear alert classification.
    Uses temporal confirmation to avoid spurious alerts.
    """
    
    # Detection thresholds
    FALL_VELOCITY_THRESHOLD = 0.8  # Normalized vertical velocity
    IDLE_DURATION_THRESHOLD = 30.0  # Seconds
    ERRATIC_MOTION_THRESHOLD = 0.5
    
    # Alert cooldowns (seconds)
    ALERT_COOLDOWN = 5.0
    
    def __init__(self):
        super().__init__("security")
        
        # Event detection accumulators
        self.fall_detector = ConfidenceAccumulator(threshold=0.7, min_duration=3)
        self.erratic_detector = ConfidenceAccumulator(threshold=0.6, min_duration=10)
        
        # State tracking
        self.idle_start_time: Optional[float] = None
        self.last_alert_time: Dict[SecurityEvent, float] = {}
        
        # Motion history for erratic detection
        self.motion_history: deque = deque(maxlen=60)
        
        # Event log
        self.event_log: List[Dict] = []
        
        # Current alert state
        self.current_alert_level = AlertLevel.NORMAL
        self.current_event = SecurityEvent.NONE
    
    def _detect_fall(self, features: PoseFeatures, action_state: ActionState) -> float:
        """
        Detect fall events based on rapid downward movement.
        
        Returns confidence score (0-1).
        """
        # Check COM vertical velocity
        com_velocity = features.motion.com_velocity
        if len(com_velocity) < 2:
            return 0.0
        
        vertical_velocity = com_velocity[1]  # Y is vertical
        
        # Combine with posture check
        is_low_posture = action_state.body_posture in (
            BodyPosture.LYING, BodyPosture.CROUCHING
        )
        
        fall_confidence = 0.0
        if vertical_velocity > self.FALL_VELOCITY_THRESHOLD:
            fall_confidence = min(vertical_velocity / 2.0, 1.0)
            
            if is_low_posture:
                fall_confidence *= 1.5
        
        return min(fall_confidence, 1.0)
    
    def _detect_erratic_behavior(self, features: PoseFeatures) -> float:
        """
        Detect erratic or suspicious movement patterns.
        
        Returns confidence score (0-1).
        """
        self.motion_history.append(features.motion.total_motion_energy)
        
        if len(self.motion_history) < 30:
            return 0.0
        
        motion_array = np.array(self.motion_history)
        
        # Calculate motion variance (high variance = erratic)
        motion_variance = np.var(motion_array)
        
        # Calculate direction changes
        motion_diff = np.diff(motion_array)
        sign_changes = np.sum(np.diff(np.sign(motion_diff)) != 0)
        
        # Normalize to confidence score
        variance_score = min(motion_variance / 5.0, 1.0)
        change_score = min(sign_changes / 20.0, 1.0)
        
        return (variance_score + change_score) / 2
    
    def _classify_activity(
        self,
        features: PoseFeatures,
        action_state: ActionState
    ) -> str:
        """Classify current activity state."""
        motion_energy = features.motion.total_motion_energy
        
        if motion_energy < 0.01:
            return "stationary"
        elif motion_energy < 0.1:
            return "minimal_activity"
        elif motion_energy < 0.5:
            return "normal_activity"
        else:
            return "high_activity"
    
    def _update_idle_tracking(
        self,
        action_state: ActionState,
        timestamp: float
    ) -> float:
        """
        Track idle duration.
        
        Returns current idle duration in seconds.
        """
        if action_state.motion_state == MotionState.IDLE:
            if self.idle_start_time is None:
                self.idle_start_time = timestamp
            return timestamp - self.idle_start_time
        else:
            self.idle_start_time = None
            return 0.0
    
    def _determine_alert_level(
        self,
        event: SecurityEvent,
        posture: BodyPosture,
        idle_duration: float
    ) -> AlertLevel:
        """Determine appropriate alert level based on detections."""
        
        if event == SecurityEvent.FALL_DETECTED:
            return AlertLevel.CRITICAL
        
        if event == SecurityEvent.LYING_DOWN:
            return AlertLevel.WARNING
        
        if event == SecurityEvent.ERRATIC_BEHAVIOR:
            return AlertLevel.WARNING
        
        if event == SecurityEvent.CROUCHING:
            return AlertLevel.ATTENTION
        
        if idle_duration > self.IDLE_DURATION_THRESHOLD:
            return AlertLevel.ATTENTION
        
        return AlertLevel.NORMAL
    
    def _can_trigger_alert(self, event: SecurityEvent, timestamp: float) -> bool:
        """Check if alert cooldown has passed."""
        last_time = self.last_alert_time.get(event, 0)
        return timestamp - last_time > self.ALERT_COOLDOWN
    
    def _log_event(
        self,
        event: SecurityEvent,
        confidence: float,
        timestamp: float
    ):
        """Log security event."""
        if event != SecurityEvent.NONE:
            self.event_log.append({
                'event': event.value,
                'confidence': confidence,
                'timestamp': timestamp,
                'time_str': time.strftime('%H:%M:%S')
            })
            
            # Limit log size
            if len(self.event_log) > 100:
                self.event_log = self.event_log[-50:]
    
    def process(
        self,
        features: PoseFeatures,
        action_state: ActionState
    ) -> SecurityResult:
        """Process pose features for security analysis."""
        
        result = SecurityResult(industry="security")
        timestamp = features.timestamp
        
        if not features.is_valid:
            result.status = "No subject detected"
            result.alert_level = AlertLevel.ATTENTION
            return result
        
        # Fall detection
        fall_confidence = self._detect_fall(features, action_state)
        fall_detected = self.fall_detector.update(fall_confidence)
        
        # Erratic behavior detection
        erratic_confidence = self._detect_erratic_behavior(features)
        erratic_detected = self.erratic_detector.update(erratic_confidence)
        
        # Activity classification
        activity_state = self._classify_activity(features, action_state)
        
        # Idle tracking
        idle_duration = self._update_idle_tracking(action_state, timestamp)
        
        # Determine current event
        event = SecurityEvent.NONE
        event_confidence = 0.0
        
        if fall_detected and self._can_trigger_alert(SecurityEvent.FALL_DETECTED, timestamp):
            event = SecurityEvent.FALL_DETECTED
            event_confidence = fall_confidence
            self.last_alert_time[event] = timestamp
        
        elif action_state.body_posture == BodyPosture.LYING:
            event = SecurityEvent.LYING_DOWN
            event_confidence = action_state.posture_confidence
        
        elif erratic_detected and self._can_trigger_alert(SecurityEvent.ERRATIC_BEHAVIOR, timestamp):
            event = SecurityEvent.ERRATIC_BEHAVIOR
            event_confidence = erratic_confidence
            self.last_alert_time[event] = timestamp
        
        elif action_state.body_posture == BodyPosture.CROUCHING:
            event = SecurityEvent.CROUCHING
            event_confidence = action_state.posture_confidence
        
        elif idle_duration > self.IDLE_DURATION_THRESHOLD:
            event = SecurityEvent.PROLONGED_IDLE
            event_confidence = min(idle_duration / 60.0, 1.0)
        
        # Log significant events
        if event != SecurityEvent.NONE and event_confidence > 0.5:
            self._log_event(event, event_confidence, timestamp)
        
        # Determine alert level
        alert_level = self._determine_alert_level(
            event, action_state.body_posture, idle_duration
        )
        
        # Update state
        self.current_alert_level = alert_level
        self.current_event = event
        
        # Build result
        result.alert_level = alert_level
        result.current_event = event
        result.activity_state = activity_state
        result.idle_duration = idle_duration
        result.motion_level = features.motion.total_motion_energy
        result.posture = action_state.body_posture
        result.event_history = self.event_log[-5:]  # Last 5 events
        
        # Status message
        if alert_level == AlertLevel.CRITICAL:
            result.status = f"⚠️ ALERT: {event.value.replace('_', ' ').upper()}"
        elif alert_level == AlertLevel.WARNING:
            result.status = f"Warning: {event.value.replace('_', ' ').title()}"
        elif alert_level == AlertLevel.ATTENTION:
            result.status = f"Attention: {event.value.replace('_', ' ').title()}"
        else:
            result.status = f"Normal - {activity_state.replace('_', ' ').title()}"
        
        result.metrics = {
            'alert': alert_level.value,
            'posture': action_state.body_posture.value,
            'activity': activity_state,
            'idle_time': f"{idle_duration:.0f}s" if idle_duration > 0 else "N/A"
        }
        
        if alert_level != AlertLevel.NORMAL:
            result.alerts = [result.status]
        
        result.confidence = features.pose.confidence
        
        return result
    
    def get_display_info(self) -> Dict[str, Any]:
        """Get display configuration for security mode."""
        # Color changes based on alert level
        color_map = {
            AlertLevel.NORMAL: (0, 200, 0),  # Green
            AlertLevel.ATTENTION: (0, 200, 255),  # Yellow
            AlertLevel.WARNING: (0, 128, 255),  # Orange
            AlertLevel.CRITICAL: (0, 0, 255)  # Red
        }
        
        return {
            'color_scheme': {
                'primary': color_map.get(self.current_alert_level, (0, 200, 0)),
                'secondary': (100, 100, 100),
                'alert': (0, 0, 255)
            },
            'metrics_position': 'right',
            'show_alert_indicator': True,
            'show_event_log': True,
            'flash_on_critical': self.current_alert_level == AlertLevel.CRITICAL
        }
    
    def reset(self):
        """Reset security interpreter state."""
        self.fall_detector.reset()
        self.erratic_detector.reset()
        self.idle_start_time = None
        self.last_alert_time.clear()
        self.motion_history.clear()
        self.event_log.clear()
        self.current_alert_level = AlertLevel.NORMAL
        self.current_event = SecurityEvent.NONE
    
    def get_export_data(self) -> Dict[str, Any]:
        """Get security session data for export."""
        return {
            'event_log': self.event_log,
            'total_events': len(self.event_log),
            'critical_events': sum(
                1 for e in self.event_log
                if e.get('event') == SecurityEvent.FALL_DETECTED.value
            )
        }
