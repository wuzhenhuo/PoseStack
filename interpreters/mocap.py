"""
Motion Capture Interpreter

Analyzes poses for animation and motion capture applications.
Provides event segmentation, key pose detection, and normalized output.
"""

import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
import json

from interpreters.base import BaseInterpreter, InterpreterResult
from core.feature_engine import PoseFeatures
from core.action_core import ActionState, MotionState
from core.pose_estimator import LandmarkIndex, POSE_CONNECTIONS
from utils.smoothing import MovingWindowBuffer


class MotionPhase(Enum):
    """Motion capture phases for segmentation."""
    IDLE = "idle"
    PREPARATION = "preparation"
    ACTION = "action"
    RECOVERY = "recovery"
    TRANSITION = "transition"


@dataclass
class KeyPose:
    """A detected key pose in the motion sequence."""
    frame_number: int
    timestamp: float
    pose_type: str
    confidence: float
    landmarks: Dict[int, List[float]] = field(default_factory=dict)


@dataclass
class MotionSegment:
    """A segment of continuous motion."""
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    phase: MotionPhase
    key_poses: List[KeyPose] = field(default_factory=list)


@dataclass
class MocapResult(InterpreterResult):
    """Motion capture specific analysis result."""
    current_phase: MotionPhase = MotionPhase.IDLE
    motion_segments: int = 0
    key_poses_detected: int = 0
    normalized_pose: Dict[str, List[float]] = field(default_factory=dict)
    current_velocity: float = 0.0
    is_transition: bool = False


class MocapInterpreter(BaseInterpreter):
    """
    Motion capture interpreter for animation pipelines.
    
    Features:
    - Motion phase segmentation
    - Key pose detection at velocity minima
    - Pose normalization (height/position invariant)
    - Structured data export for animation tools
    
    Design:
    Provides clean, normalized pose data suitable for driving
    animation rigs and motion analysis pipelines.
    """
    
    # Motion detection thresholds
    MOTION_START_THRESHOLD = 0.05
    MOTION_END_THRESHOLD = 0.02
    KEY_POSE_VELOCITY_THRESHOLD = 0.02
    
    def __init__(self):
        super().__init__("mocap")
        
        # Motion segmentation
        self.segments: List[MotionSegment] = []
        self.current_segment: Optional[MotionSegment] = None
        
        # Key pose detection
        self.key_poses: List[KeyPose] = []
        self.velocity_buffer = MovingWindowBuffer(15)
        
        # Phase tracking
        self.current_phase = MotionPhase.IDLE
        self.phase_start_frame = 0
        
        # Pose export buffer
        self.pose_buffer: List[Dict] = []
        self.max_buffer_size = 3000  # ~100 seconds at 30fps
    
    def _normalize_pose(self, features: PoseFeatures) -> Dict[str, List[float]]:
        """
        Normalize pose to height and position invariant representation.
        
        Outputs coordinates relative to hip center, scaled by torso height.
        """
        pose = features.pose
        normalized = {}
        
        # Get hip center as origin
        left_hip = pose.world_landmarks.get(LandmarkIndex.LEFT_HIP)
        right_hip = pose.world_landmarks.get(LandmarkIndex.RIGHT_HIP)
        
        if not left_hip or not right_hip:
            return normalized
        
        hip_center = np.array([
            (left_hip.x + right_hip.x) / 2,
            (left_hip.y + right_hip.y) / 2,
            (left_hip.z + right_hip.z) / 2
        ])
        
        # Get torso height for scaling
        left_shoulder = pose.world_landmarks.get(LandmarkIndex.LEFT_SHOULDER)
        right_shoulder = pose.world_landmarks.get(LandmarkIndex.RIGHT_SHOULDER)
        
        if not left_shoulder or not right_shoulder:
            return normalized
        
        shoulder_center = np.array([
            (left_shoulder.x + right_shoulder.x) / 2,
            (left_shoulder.y + right_shoulder.y) / 2,
            (left_shoulder.z + right_shoulder.z) / 2
        ])
        
        torso_height = np.linalg.norm(shoulder_center - hip_center)
        if torso_height < 0.01:
            torso_height = 1.0
        
        # Normalize all landmarks
        for idx in LandmarkIndex:
            landmark = pose.world_landmarks.get(idx)
            if landmark:
                pos = np.array([landmark.x, landmark.y, landmark.z])
                normalized_pos = (pos - hip_center) / torso_height
                normalized[idx.name.lower()] = normalized_pos.tolist()
        
        return normalized
    
    def _detect_motion_phase(
        self,
        features: PoseFeatures,
        action_state: ActionState
    ) -> MotionPhase:
        """
        Detect current motion phase for segmentation.
        """
        motion_energy = features.motion.total_motion_energy
        self.velocity_buffer.add(motion_energy)
        
        if len(self.velocity_buffer) < 5:
            return MotionPhase.IDLE
        
        velocities = self.velocity_buffer.get_numpy()
        current_velocity = velocities[-1]
        avg_velocity = np.mean(velocities[-5:])
        velocity_trend = np.mean(np.diff(velocities[-5:]))
        
        # Phase detection logic
        if avg_velocity < self.MOTION_END_THRESHOLD:
            return MotionPhase.IDLE
        
        if self.current_phase == MotionPhase.IDLE:
            if avg_velocity > self.MOTION_START_THRESHOLD:
                return MotionPhase.PREPARATION
        
        elif self.current_phase == MotionPhase.PREPARATION:
            if velocity_trend > 0:
                return MotionPhase.ACTION
            elif avg_velocity < self.MOTION_START_THRESHOLD:
                return MotionPhase.IDLE
        
        elif self.current_phase == MotionPhase.ACTION:
            if velocity_trend < -0.01:
                return MotionPhase.RECOVERY
        
        elif self.current_phase == MotionPhase.RECOVERY:
            if avg_velocity < self.MOTION_END_THRESHOLD:
                return MotionPhase.TRANSITION
            elif velocity_trend > 0.01:
                return MotionPhase.ACTION
        
        elif self.current_phase == MotionPhase.TRANSITION:
            if avg_velocity < self.MOTION_END_THRESHOLD:
                return MotionPhase.IDLE
            elif avg_velocity > self.MOTION_START_THRESHOLD:
                return MotionPhase.PREPARATION
        
        return self.current_phase
    
    def _detect_key_pose(
        self,
        features: PoseFeatures,
        normalized_pose: Dict
    ) -> Optional[KeyPose]:
        """
        Detect key poses at velocity minima.
        
        Key poses are moments of relative stillness in motion.
        """
        if len(self.velocity_buffer) < 10:
            return None
        
        velocities = self.velocity_buffer.get_numpy()
        current = velocities[-1]
        
        # Check for local minimum (valley)
        if len(velocities) >= 5:
            window = velocities[-5:]
            if current == min(window) and current < self.KEY_POSE_VELOCITY_THRESHOLD:
                # Determine pose type based on joint configuration
                pose_type = self._classify_pose_type(features)
                
                key_pose = KeyPose(
                    frame_number=features.frame_number,
                    timestamp=features.timestamp,
                    pose_type=pose_type,
                    confidence=features.pose.confidence,
                    landmarks={
                        idx.value: coords
                        for idx, coords in normalized_pose.items()
                        if isinstance(idx, str)
                    }
                )
                return key_pose
        
        return None
    
    def _classify_pose_type(self, features: PoseFeatures) -> str:
        """Classify the type of pose based on joint configuration."""
        angles = features.angles
        
        # Simple pose classification
        avg_arm_angle = (angles.left_shoulder + angles.right_shoulder) / 2
        avg_leg_angle = (angles.left_knee + angles.right_knee) / 2
        
        if avg_arm_angle > 120:
            if avg_leg_angle < 120:
                return "arms_up_squat"
            return "arms_raised"
        
        if avg_leg_angle < 100:
            return "deep_squat"
        elif avg_leg_angle < 140:
            return "squat"
        
        if angles.torso_lean > 45:
            return "bending"
        
        return "neutral"
    
    def _update_segments(
        self,
        phase: MotionPhase,
        frame_number: int,
        timestamp: float
    ):
        """Update motion segments based on phase changes."""
        if phase != self.current_phase:
            # End current segment
            if self.current_segment:
                self.current_segment.end_frame = frame_number
                self.current_segment.end_time = timestamp
                self.segments.append(self.current_segment)
            
            # Start new segment
            self.current_segment = MotionSegment(
                start_frame=frame_number,
                end_frame=frame_number,
                start_time=timestamp,
                end_time=timestamp,
                phase=phase
            )
            
            self.phase_start_frame = frame_number
        
        self.current_phase = phase
    
    def _buffer_pose(self, features: PoseFeatures, normalized_pose: Dict):
        """Buffer pose data for export."""
        pose_data = {
            'frame': features.frame_number,
            'timestamp': features.timestamp,
            'landmarks': normalized_pose,
            'angles': features.angles.to_dict(),
            'confidence': features.pose.confidence
        }
        
        self.pose_buffer.append(pose_data)
        
        # Limit buffer size
        if len(self.pose_buffer) > self.max_buffer_size:
            self.pose_buffer = self.pose_buffer[-self.max_buffer_size // 2:]
    
    def process(
        self,
        features: PoseFeatures,
        action_state: ActionState
    ) -> MocapResult:
        """Process pose features for motion capture analysis."""
        
        result = MocapResult(industry="mocap")
        
        if not features.is_valid:
            result.status = "No pose detected"
            return result
        
        # Normalize pose
        normalized_pose = self._normalize_pose(features)
        
        # Detect motion phase
        phase = self._detect_motion_phase(features, action_state)
        
        # Update segments
        self._update_segments(phase, features.frame_number, features.timestamp)
        
        # Detect key poses
        key_pose = self._detect_key_pose(features, normalized_pose)
        if key_pose:
            self.key_poses.append(key_pose)
            if self.current_segment:
                self.current_segment.key_poses.append(key_pose)
        
        # Buffer pose for export
        self._buffer_pose(features, normalized_pose)
        
        # Build result
        result.current_phase = phase
        result.motion_segments = len(self.segments)
        result.key_poses_detected = len(self.key_poses)
        result.normalized_pose = normalized_pose
        result.current_velocity = features.motion.total_motion_energy
        result.is_transition = phase == MotionPhase.TRANSITION
        
        result.status = f"Phase: {phase.value.title()} | Segments: {len(self.segments)}"
        
        result.metrics = {
            'phase': phase.value,
            'segments': len(self.segments),
            'key_poses': len(self.key_poses),
            'velocity': f"{result.current_velocity:.3f}",
            'buffer': f"{len(self.pose_buffer)} frames"
        }
        
        result.confidence = features.pose.confidence
        
        return result
    
    def get_display_info(self) -> Dict[str, Any]:
        """Get display configuration for mocap mode."""
        return {
            'color_scheme': {
                'primary': (255, 150, 0),  # Blue-ish
                'secondary': (200, 100, 255),  # Purple
                'alert': (0, 255, 255)  # Yellow
            },
            'metrics_position': 'right',
            'show_phase_indicator': True,
            'show_key_pose_markers': True,
            'show_velocity_graph': True
        }
    
    def reset(self):
        """Reset mocap interpreter state."""
        self.segments.clear()
        self.current_segment = None
        self.key_poses.clear()
        self.velocity_buffer.clear()
        self.current_phase = MotionPhase.IDLE
        self.phase_start_frame = 0
        self.pose_buffer.clear()
    
    def get_export_data(self) -> Dict[str, Any]:
        """Get motion capture data for export."""
        return {
            'poses': self.pose_buffer,
            'segments': [
                {
                    'start_frame': s.start_frame,
                    'end_frame': s.end_frame,
                    'start_time': s.start_time,
                    'end_time': s.end_time,
                    'phase': s.phase.value,
                    'key_pose_count': len(s.key_poses)
                }
                for s in self.segments
            ],
            'key_poses': [
                {
                    'frame': kp.frame_number,
                    'timestamp': kp.timestamp,
                    'type': kp.pose_type,
                    'confidence': kp.confidence
                }
                for kp in self.key_poses
            ],
            'total_frames': len(self.pose_buffer),
            'total_segments': len(self.segments),
            'total_key_poses': len(self.key_poses)
        }
