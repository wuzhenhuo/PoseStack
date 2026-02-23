"""
Action & Event Core

Temporal analysis engine that detects motion states and key events.
Provides the foundation for industry-specific action recognition.

Design Philosophy:
- State machine for motion phase tracking
- Temporal smoothing prevents label flickering
- Confidence scores for reliable event detection
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum
from collections import deque

from core.feature_engine import PoseFeatures
from utils.smoothing import LabelSmoother, ConfidenceAccumulator, MovingWindowBuffer


class MotionState(Enum):
    """
    Basic motion states detected from pose features.
    
    These are fundamental states shared across industries.
    """
    UNKNOWN = "unknown"
    IDLE = "idle"
    ACTIVE = "active"
    TRANSITIONING = "transitioning"


class BodyPosture(Enum):
    """
    Body posture classifications.
    """
    STANDING = "standing"
    SITTING = "sitting"
    CROUCHING = "crouching"
    LYING = "lying"
    BENDING = "bending"
    UNKNOWN = "unknown"


@dataclass
class DetectedEvent:
    """
    A detected event with metadata.
    
    Attributes:
        event_type: Type of event detected
        confidence: Detection confidence (0-1)
        timestamp: When the event occurred
        frame_number: Frame number of detection
        data: Additional event-specific data
    """
    event_type: str
    confidence: float
    timestamp: float
    frame_number: int
    data: Dict = field(default_factory=dict)


@dataclass
class ActionState:
    """
    Current state of the action detection system.
    
    This is the output consumed by industry interpreters.
    """
    # Motion classification
    motion_state: MotionState = MotionState.UNKNOWN
    body_posture: BodyPosture = BodyPosture.UNKNOWN
    
    # Motion energy (0-1 normalized)
    motion_intensity: float = 0.0
    
    # Detected events this frame
    events: List[DetectedEvent] = field(default_factory=list)
    
    # Temporal context
    state_duration: float = 0.0  # How long in current state
    last_transition_time: float = 0.0
    
    # Confidence in classifications
    motion_confidence: float = 0.0
    posture_confidence: float = 0.0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for export."""
        return {
            'motion_state': self.motion_state.value,
            'body_posture': self.body_posture.value,
            'motion_intensity': self.motion_intensity,
            'state_duration': self.state_duration,
            'motion_confidence': self.motion_confidence,
            'posture_confidence': self.posture_confidence,
            'events': [
                {
                    'type': e.event_type,
                    'confidence': e.confidence,
                    'timestamp': e.timestamp
                }
                for e in self.events
            ]
        }


class ActionCore:
    """
    Temporal analysis engine for motion state and event detection.
    
    Design Philosophy:
    - Accumulates features in temporal windows
    - Recognizes motion states with stability
    - Detects key events with confidence thresholds
    
    This core provides generic action/state detection that
    industry interpreters can build upon.
    
    Usage:
        core = ActionCore()
        action_state = core.process(pose_features)
        if action_state.motion_state == MotionState.ACTIVE:
            # Handle active motion
    """
    
    # Thresholds for motion classification
    IDLE_MOTION_THRESHOLD = 0.02
    ACTIVE_MOTION_THRESHOLD = 0.1
    
    # Posture thresholds (normalized Y coordinates)
    STANDING_HIP_HEIGHT = 0.6
    SITTING_HIP_HEIGHT = 0.75
    CROUCHING_HIP_HEIGHT = 0.85
    
    def __init__(
        self,
        window_size: int = 30,
        state_stability_frames: int = 5,
        event_confidence_threshold: float = 0.7
    ):
        """
        Initialize action core.
        
        Args:
            window_size: Size of temporal analysis window
            state_stability_frames: Frames required to confirm state change
            event_confidence_threshold: Minimum confidence for event detection
        """
        self.window_size = window_size
        self.event_confidence_threshold = event_confidence_threshold
        
        # Feature history
        self.feature_buffer = MovingWindowBuffer(window_size)
        
        # State smoothing
        self.motion_smoother = LabelSmoother(state_stability_frames)
        self.posture_smoother = LabelSmoother(state_stability_frames)
        
        # Event detectors
        self.event_accumulators: Dict[str, ConfidenceAccumulator] = {
            'sudden_motion': ConfidenceAccumulator(threshold=0.8, min_duration=2),
            'fall': ConfidenceAccumulator(threshold=0.7, min_duration=3),
            'pose_hold': ConfidenceAccumulator(threshold=0.6, min_duration=15)
        }
        
        # State tracking
        self.current_motion_state = MotionState.UNKNOWN
        self.current_posture = BodyPosture.UNKNOWN
        self.state_start_time = 0.0
        self.last_timestamp = 0.0
    
    def _classify_motion_state(
        self,
        features: PoseFeatures
    ) -> Tuple[MotionState, float]:
        """
        Classify current motion state from features.
        
        Returns:
            Tuple of (state, confidence)
        """
        motion_energy = features.motion.total_motion_energy
        
        # Normalize motion energy
        normalized_energy = min(motion_energy / 10.0, 1.0)
        
        if normalized_energy < self.IDLE_MOTION_THRESHOLD:
            return MotionState.IDLE, 1.0 - normalized_energy / self.IDLE_MOTION_THRESHOLD
        elif normalized_energy > self.ACTIVE_MOTION_THRESHOLD:
            return MotionState.ACTIVE, min(normalized_energy / self.ACTIVE_MOTION_THRESHOLD, 1.0)
        else:
            return MotionState.TRANSITIONING, 0.5
    
    def _classify_body_posture(
        self,
        features: PoseFeatures
    ) -> Tuple[BodyPosture, float]:
        """
        Classify body posture from pose features.
        
        Uses normalized Y coordinates where 0 = top, 1 = bottom of frame.
        
        Returns:
            Tuple of (posture, confidence)
        """
        pose = features.pose
        
        # Get key landmark positions (normalized)
        from core.pose_estimator import LandmarkIndex
        
        left_hip = pose.landmarks.get(LandmarkIndex.LEFT_HIP)
        right_hip = pose.landmarks.get(LandmarkIndex.RIGHT_HIP)
        left_shoulder = pose.landmarks.get(LandmarkIndex.LEFT_SHOULDER)
        right_shoulder = pose.landmarks.get(LandmarkIndex.RIGHT_SHOULDER)
        
        if not all([left_hip, right_hip, left_shoulder, right_shoulder]):
            return BodyPosture.UNKNOWN, 0.0
        
        # Average hip and shoulder heights
        hip_height = (left_hip.y + right_hip.y) / 2
        shoulder_height = (left_shoulder.y + right_shoulder.y) / 2
        
        # Torso angle from vertical
        torso_lean = features.angles.torso_lean
        
        confidence = 0.8
        
        # Check for lying down (shoulders and hips at similar height, high Y)
        if abs(hip_height - shoulder_height) < 0.1 and hip_height > 0.8:
            return BodyPosture.LYING, confidence
        
        # Check based on hip height and torso angle
        if torso_lean > 45:
            return BodyPosture.BENDING, confidence
        
        if hip_height > self.CROUCHING_HIP_HEIGHT:
            return BodyPosture.CROUCHING, confidence
        elif hip_height > self.SITTING_HIP_HEIGHT:
            return BodyPosture.SITTING, confidence
        else:
            return BodyPosture.STANDING, confidence
    
    def _detect_events(
        self,
        features: PoseFeatures,
        prev_state: MotionState
    ) -> List[DetectedEvent]:
        """
        Detect events from current features and state.
        
        Returns:
            List of detected events
        """
        events = []
        timestamp = features.timestamp
        frame_number = features.frame_number
        
        # Sudden motion detection
        motion_energy = features.motion.total_motion_energy
        sudden_motion_conf = min(motion_energy / 5.0, 1.0)
        
        if self.event_accumulators['sudden_motion'].update(sudden_motion_conf):
            events.append(DetectedEvent(
                event_type='sudden_motion',
                confidence=sudden_motion_conf,
                timestamp=timestamp,
                frame_number=frame_number,
                data={'energy': motion_energy}
            ))
        
        # Fall detection - rapid downward COM movement
        com_velocity = features.motion.com_velocity
        if len(com_velocity) >= 2:
            downward_velocity = com_velocity[1]  # Y velocity (positive = down)
            fall_conf = min(max(downward_velocity - 0.5, 0) / 2.0, 1.0)
            
            if self.event_accumulators['fall'].update(fall_conf):
                events.append(DetectedEvent(
                    event_type='fall',
                    confidence=fall_conf,
                    timestamp=timestamp,
                    frame_number=frame_number,
                    data={'velocity': float(downward_velocity)}
                ))
        
        # Pose hold detection - low motion for sustained period
        stability = features.stability.position_stability
        pose_hold_conf = stability if features.motion.total_motion_energy < 0.05 else 0
        
        if self.event_accumulators['pose_hold'].update(pose_hold_conf):
            events.append(DetectedEvent(
                event_type='pose_hold',
                confidence=pose_hold_conf,
                timestamp=timestamp,
                frame_number=frame_number,
                data={'stability': stability}
            ))
        
        return events
    
    def _compute_motion_intensity(self, features: PoseFeatures) -> float:
        """
        Compute normalized motion intensity (0-1).
        """
        energy = features.motion.total_motion_energy
        # Normalize using typical motion energy range
        return min(energy / 10.0, 1.0)
    
    def process(self, features: PoseFeatures) -> ActionState:
        """
        Process pose features and produce action state.
        
        Args:
            features: Computed pose features for current frame
            
        Returns:
            Current action state with classifications and events
        """
        state = ActionState()
        
        if not features.is_valid:
            return state
        
        # Add to history
        self.feature_buffer.add(features)
        
        # Classify motion state with smoothing
        raw_motion_state, motion_conf = self._classify_motion_state(features)
        smoothed_state_name = self.motion_smoother.update(raw_motion_state.value)
        state.motion_state = MotionState(smoothed_state_name)
        state.motion_confidence = motion_conf
        
        # Classify body posture with smoothing
        raw_posture, posture_conf = self._classify_body_posture(features)
        smoothed_posture_name = self.posture_smoother.update(raw_posture.value)
        state.body_posture = BodyPosture(smoothed_posture_name)
        state.posture_confidence = posture_conf
        
        # Compute motion intensity
        state.motion_intensity = self._compute_motion_intensity(features)
        
        # Detect events
        state.events = self._detect_events(features, self.current_motion_state)
        
        # Track state duration
        if state.motion_state != self.current_motion_state:
            self.state_start_time = features.timestamp
            self.current_motion_state = state.motion_state
        
        state.state_duration = features.timestamp - self.state_start_time
        state.last_transition_time = self.state_start_time
        
        self.last_timestamp = features.timestamp
        
        return state
    
    def get_feature_window(self) -> List[PoseFeatures]:
        """
        Get the current feature window for temporal analysis.
        
        Returns:
            List of recent pose features
        """
        return self.feature_buffer.get_values()
    
    def reset(self):
        """Reset action core state."""
        self.feature_buffer.clear()
        self.motion_smoother.reset()
        self.posture_smoother.reset()
        
        for accumulator in self.event_accumulators.values():
            accumulator.reset()
        
        self.current_motion_state = MotionState.UNKNOWN
        self.current_posture = BodyPosture.UNKNOWN
        self.state_start_time = 0.0
        self.last_timestamp = 0.0
