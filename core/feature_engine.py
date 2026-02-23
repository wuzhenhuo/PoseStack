"""
Pose Feature Engine

Computes reusable features from pose sequences.
These features serve as the foundation for all industry interpretation layers.

Design Philosophy:
- Features are computed once and shared across interpretations
- All features are normalized for consistency
- Temporal features (velocity, acceleration) require pose history
"""

import numpy as np
from typing import Dict, Optional, List
from dataclasses import dataclass, field
from collections import deque

from core.pose_estimator import PoseResult, LandmarkIndex, Landmark
from utils.math_utils import (
    calculate_angle_3points,
    calculate_distance,
    calculate_velocity,
    calculate_acceleration,
    weighted_centroid
)
from utils.smoothing import OneEuroFilter, MovingWindowBuffer


@dataclass
class JointAngles:
    """
    Collection of computed joint angles.
    
    All angles are in degrees (0-180).
    """
    # Upper body
    left_elbow: float = 0.0
    right_elbow: float = 0.0
    left_shoulder: float = 0.0
    right_shoulder: float = 0.0
    
    # Lower body
    left_hip: float = 0.0
    right_hip: float = 0.0
    left_knee: float = 0.0
    right_knee: float = 0.0
    
    # Spine
    neck_angle: float = 0.0
    torso_lean: float = 0.0
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            'left_elbow': self.left_elbow,
            'right_elbow': self.right_elbow,
            'left_shoulder': self.left_shoulder,
            'right_shoulder': self.right_shoulder,
            'left_hip': self.left_hip,
            'right_hip': self.right_hip,
            'left_knee': self.left_knee,
            'right_knee': self.right_knee,
            'neck_angle': self.neck_angle,
            'torso_lean': self.torso_lean
        }


@dataclass
class SymmetryMetrics:
    """
    Left-right symmetry measurements.
    
    Values range from 0 (perfectly symmetric) to 1 (maximally asymmetric).
    """
    shoulder_height: float = 0.0
    hip_height: float = 0.0
    arm_angle: float = 0.0
    leg_angle: float = 0.0
    overall: float = 0.0
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            'shoulder_height': self.shoulder_height,
            'hip_height': self.hip_height,
            'arm_angle': self.arm_angle,
            'leg_angle': self.leg_angle,
            'overall': self.overall
        }


@dataclass
class MotionMetrics:
    """
    Motion-related measurements computed from pose sequence.
    """
    # Center of mass
    com_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    com_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    com_speed: float = 0.0
    
    # Per-joint motion
    joint_velocities: Dict[LandmarkIndex, np.ndarray] = field(default_factory=dict)
    joint_accelerations: Dict[LandmarkIndex, np.ndarray] = field(default_factory=dict)
    
    # Aggregate motion
    total_motion_energy: float = 0.0
    max_joint_speed: float = 0.0
    
    def to_dict(self) -> Dict[str, any]:
        """Convert to dictionary (excluding numpy arrays)."""
        return {
            'com_position': self.com_position.tolist(),
            'com_velocity': self.com_velocity.tolist(),
            'com_speed': self.com_speed,
            'total_motion_energy': self.total_motion_energy,
            'max_joint_speed': self.max_joint_speed
        }


@dataclass
class StabilityMetrics:
    """
    Stability and balance measurements.
    """
    # Position stability (variance over time)
    position_stability: float = 1.0  # 0 = unstable, 1 = stable
    
    # Postural stability
    base_of_support_width: float = 0.0
    com_over_base: bool = True
    
    # Motion smoothness (jerk-based)
    smoothness_score: float = 1.0  # 0 = jerky, 1 = smooth
    
    def to_dict(self) -> Dict[str, any]:
        """Convert to dictionary."""
        return {
            'position_stability': self.position_stability,
            'base_of_support_width': self.base_of_support_width,
            'com_over_base': self.com_over_base,
            'smoothness_score': self.smoothness_score
        }


@dataclass
class PoseFeatures:
    """
    Complete set of computed features for a single frame.
    
    This is the main output of the feature engine, consumed by
    all industry interpretation layers.
    """
    # Raw pose data
    pose: PoseResult = field(default_factory=PoseResult)
    
    # Computed features
    angles: JointAngles = field(default_factory=JointAngles)
    symmetry: SymmetryMetrics = field(default_factory=SymmetryMetrics)
    motion: MotionMetrics = field(default_factory=MotionMetrics)
    stability: StabilityMetrics = field(default_factory=StabilityMetrics)
    
    # Relative distances (normalized by torso height)
    relative_distances: Dict[str, float] = field(default_factory=dict)
    
    # Metadata
    timestamp: float = 0.0
    frame_number: int = 0
    is_valid: bool = False
    
    def to_dict(self) -> Dict:
        """Convert all features to dictionary for export."""
        return {
            'timestamp': self.timestamp,
            'frame_number': self.frame_number,
            'is_valid': self.is_valid,
            'angles': self.angles.to_dict(),
            'symmetry': self.symmetry.to_dict(),
            'motion': self.motion.to_dict(),
            'stability': self.stability.to_dict(),
            'relative_distances': self.relative_distances
        }


class FeatureEngine:
    """
    Computes pose features from raw pose estimation results.
    
    Design Philosophy:
    - Stateful: Maintains history for temporal features
    - Efficient: Computes features once per frame
    - Complete: Provides all features needed by interpreters
    
    Usage:
        engine = FeatureEngine()
        features = engine.process(pose_result)
        # All interpreters use the same features
        fitness_result = fitness_interpreter.analyze(features)
        security_result = security_interpreter.analyze(features)
    """
    
    # Joints used for center of mass calculation with weights
    COM_JOINTS = {
        LandmarkIndex.LEFT_SHOULDER: 0.1,
        LandmarkIndex.RIGHT_SHOULDER: 0.1,
        LandmarkIndex.LEFT_HIP: 0.2,
        LandmarkIndex.RIGHT_HIP: 0.2,
        LandmarkIndex.LEFT_KNEE: 0.1,
        LandmarkIndex.RIGHT_KNEE: 0.1,
        LandmarkIndex.LEFT_ANKLE: 0.1,
        LandmarkIndex.RIGHT_ANKLE: 0.1
    }
    
    def __init__(
        self,
        history_size: int = 30,
        smoothing_alpha: float = 0.3
    ):
        """
        Initialize feature engine.
        
        Args:
            history_size: Number of frames to keep for temporal analysis
            smoothing_alpha: Smoothing factor for filters
        """
        self.history_size = history_size
        
        # Pose history for temporal features
        self.pose_history: deque = deque(maxlen=history_size)
        self.feature_history: deque = deque(maxlen=history_size)
        
        # Smoothing filters for each joint
        self.joint_filters: Dict[LandmarkIndex, OneEuroFilter] = {}
        
        # COM history for stability
        self.com_buffer = MovingWindowBuffer(history_size)
        
        # State
        self.prev_timestamp: float = 0.0
        self.frame_count: int = 0
    
    def _get_landmark_pos(
        self,
        pose: PoseResult,
        index: LandmarkIndex,
        use_world: bool = True
    ) -> Optional[np.ndarray]:
        """Get landmark position as numpy array."""
        landmarks = pose.world_landmarks if use_world else pose.landmarks
        if index in landmarks:
            return landmarks[index].to_numpy()
        return None
    
    def _compute_joint_angles(self, pose: PoseResult) -> JointAngles:
        """
        Compute all joint angles from pose.
        
        Uses world coordinates for accurate 3D angle computation.
        """
        angles = JointAngles()
        
        # Define angle triplets: (point_a, vertex, point_c)
        angle_definitions = {
            'left_elbow': (LandmarkIndex.LEFT_SHOULDER, LandmarkIndex.LEFT_ELBOW, LandmarkIndex.LEFT_WRIST),
            'right_elbow': (LandmarkIndex.RIGHT_SHOULDER, LandmarkIndex.RIGHT_ELBOW, LandmarkIndex.RIGHT_WRIST),
            'left_shoulder': (LandmarkIndex.LEFT_HIP, LandmarkIndex.LEFT_SHOULDER, LandmarkIndex.LEFT_ELBOW),
            'right_shoulder': (LandmarkIndex.RIGHT_HIP, LandmarkIndex.RIGHT_SHOULDER, LandmarkIndex.RIGHT_ELBOW),
            'left_hip': (LandmarkIndex.LEFT_SHOULDER, LandmarkIndex.LEFT_HIP, LandmarkIndex.LEFT_KNEE),
            'right_hip': (LandmarkIndex.RIGHT_SHOULDER, LandmarkIndex.RIGHT_HIP, LandmarkIndex.RIGHT_KNEE),
            'left_knee': (LandmarkIndex.LEFT_HIP, LandmarkIndex.LEFT_KNEE, LandmarkIndex.LEFT_ANKLE),
            'right_knee': (LandmarkIndex.RIGHT_HIP, LandmarkIndex.RIGHT_KNEE, LandmarkIndex.RIGHT_ANKLE)
        }
        
        for name, (a_idx, b_idx, c_idx) in angle_definitions.items():
            pos_a = self._get_landmark_pos(pose, a_idx)
            pos_b = self._get_landmark_pos(pose, b_idx)
            pos_c = self._get_landmark_pos(pose, c_idx)
            
            if pos_a is not None and pos_b is not None and pos_c is not None:
                angle = calculate_angle_3points(pos_a, pos_b, pos_c)
                setattr(angles, name, angle)
        
        # Compute torso lean angle
        left_shoulder = self._get_landmark_pos(pose, LandmarkIndex.LEFT_SHOULDER)
        right_shoulder = self._get_landmark_pos(pose, LandmarkIndex.RIGHT_SHOULDER)
        left_hip = self._get_landmark_pos(pose, LandmarkIndex.LEFT_HIP)
        right_hip = self._get_landmark_pos(pose, LandmarkIndex.RIGHT_HIP)
        
        if all(p is not None for p in [left_shoulder, right_shoulder, left_hip, right_hip]):
            shoulder_mid = (left_shoulder + right_shoulder) / 2
            hip_mid = (left_hip + right_hip) / 2
            
            # Angle from vertical
            torso_vector = shoulder_mid - hip_mid
            vertical = np.array([0, -1, 0])  # Y is down in image coords
            
            if np.linalg.norm(torso_vector) > 0:
                cos_angle = np.dot(torso_vector, vertical) / (
                    np.linalg.norm(torso_vector) * np.linalg.norm(vertical)
                )
                angles.torso_lean = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
        
        return angles
    
    def _compute_symmetry(self, pose: PoseResult) -> SymmetryMetrics:
        """Compute left-right symmetry metrics."""
        symmetry = SymmetryMetrics()
        
        # Shoulder height difference
        left_shoulder = self._get_landmark_pos(pose, LandmarkIndex.LEFT_SHOULDER)
        right_shoulder = self._get_landmark_pos(pose, LandmarkIndex.RIGHT_SHOULDER)
        
        if left_shoulder is not None and right_shoulder is not None:
            height_diff = abs(left_shoulder[1] - right_shoulder[1])
            shoulder_width = abs(left_shoulder[0] - right_shoulder[0])
            if shoulder_width > 0:
                symmetry.shoulder_height = min(height_diff / shoulder_width, 1.0)
        
        # Hip height difference
        left_hip = self._get_landmark_pos(pose, LandmarkIndex.LEFT_HIP)
        right_hip = self._get_landmark_pos(pose, LandmarkIndex.RIGHT_HIP)
        
        if left_hip is not None and right_hip is not None:
            height_diff = abs(left_hip[1] - right_hip[1])
            hip_width = abs(left_hip[0] - right_hip[0])
            if hip_width > 0:
                symmetry.hip_height = min(height_diff / hip_width, 1.0)
        
        # Compute overall symmetry as average of all metrics
        metrics = [symmetry.shoulder_height, symmetry.hip_height]
        symmetry.overall = np.mean(metrics)
        
        return symmetry
    
    def _compute_motion(
        self,
        pose: PoseResult,
        dt: float
    ) -> MotionMetrics:
        """Compute motion-related metrics using pose history."""
        motion = MotionMetrics()
        
        # Compute center of mass
        com_points = []
        com_weights = []
        
        for joint_idx, weight in self.COM_JOINTS.items():
            pos = self._get_landmark_pos(pose, joint_idx)
            if pos is not None:
                com_points.append(pos)
                com_weights.append(weight)
        
        if com_points:
            com_points = np.array(com_points)
            com_weights = np.array(com_weights)
            motion.com_position = weighted_centroid(com_points, com_weights)
            self.com_buffer.add(motion.com_position.copy())
        
        # Compute velocities if we have history
        if len(self.pose_history) > 0 and dt > 0:
            prev_pose = self.pose_history[-1]
            
            # COM velocity
            if len(self.com_buffer) > 1:
                prev_com = self.com_buffer.get_values()[-2]
                motion.com_velocity = calculate_velocity(
                    motion.com_position, prev_com, dt
                )
                motion.com_speed = float(np.linalg.norm(motion.com_velocity))
            
            # Per-joint velocities
            max_speed = 0.0
            total_energy = 0.0
            
            for joint_idx in LandmarkIndex:
                curr_pos = self._get_landmark_pos(pose, joint_idx)
                prev_pos = self._get_landmark_pos(prev_pose, joint_idx)
                
                if curr_pos is not None and prev_pos is not None:
                    velocity = calculate_velocity(curr_pos, prev_pos, dt)
                    motion.joint_velocities[joint_idx] = velocity
                    
                    speed = np.linalg.norm(velocity)
                    max_speed = max(max_speed, speed)
                    total_energy += speed ** 2
                    
                    # Compute acceleration if we have velocity history
                    if len(self.feature_history) > 0:
                        prev_features = self.feature_history[-1]
                        if joint_idx in prev_features.motion.joint_velocities:
                            prev_vel = prev_features.motion.joint_velocities[joint_idx]
                            accel = calculate_acceleration(velocity, prev_vel, dt)
                            motion.joint_accelerations[joint_idx] = accel
            
            motion.max_joint_speed = max_speed
            motion.total_motion_energy = total_energy
        
        return motion
    
    def _compute_stability(self, motion: MotionMetrics) -> StabilityMetrics:
        """Compute stability metrics from motion and history."""
        stability = StabilityMetrics()
        
        # Position stability from COM variance
        if self.com_buffer.is_full():
            com_values = self.com_buffer.get_numpy()
            com_variance = np.var(com_values, axis=0).sum()
            # Map variance to 0-1 stability score
            stability.position_stability = 1.0 / (1.0 + com_variance * 100)
        
        # Smoothness from jerk (derivative of acceleration)
        if len(self.feature_history) >= 2:
            prev_features = self.feature_history[-1]
            
            total_jerk = 0.0
            jerk_count = 0
            
            for joint_idx, accel in motion.joint_accelerations.items():
                if joint_idx in prev_features.motion.joint_accelerations:
                    prev_accel = prev_features.motion.joint_accelerations[joint_idx]
                    jerk = np.linalg.norm(accel - prev_accel)
                    total_jerk += jerk
                    jerk_count += 1
            
            if jerk_count > 0:
                avg_jerk = total_jerk / jerk_count
                # Map jerk to smoothness score
                stability.smoothness_score = 1.0 / (1.0 + avg_jerk * 10)
        
        return stability
    
    def _compute_relative_distances(self, pose: PoseResult) -> Dict[str, float]:
        """
        Compute relative distances between key body parts.
        
        Distances are normalized by torso height for scale invariance.
        """
        distances = {}
        
        # Calculate torso height for normalization
        left_shoulder = self._get_landmark_pos(pose, LandmarkIndex.LEFT_SHOULDER)
        right_shoulder = self._get_landmark_pos(pose, LandmarkIndex.RIGHT_SHOULDER)
        left_hip = self._get_landmark_pos(pose, LandmarkIndex.LEFT_HIP)
        right_hip = self._get_landmark_pos(pose, LandmarkIndex.RIGHT_HIP)
        
        if all(p is not None for p in [left_shoulder, right_shoulder, left_hip, right_hip]):
            shoulder_mid = (left_shoulder + right_shoulder) / 2
            hip_mid = (left_hip + right_hip) / 2
            torso_height = calculate_distance(shoulder_mid, hip_mid)
            
            if torso_height > 0:
                # Wrist to hip distances
                left_wrist = self._get_landmark_pos(pose, LandmarkIndex.LEFT_WRIST)
                right_wrist = self._get_landmark_pos(pose, LandmarkIndex.RIGHT_WRIST)
                
                if left_wrist is not None:
                    distances['left_wrist_to_hip'] = calculate_distance(
                        left_wrist, hip_mid
                    ) / torso_height
                
                if right_wrist is not None:
                    distances['right_wrist_to_hip'] = calculate_distance(
                        right_wrist, hip_mid
                    ) / torso_height
                
                # Ankle separation
                left_ankle = self._get_landmark_pos(pose, LandmarkIndex.LEFT_ANKLE)
                right_ankle = self._get_landmark_pos(pose, LandmarkIndex.RIGHT_ANKLE)
                
                if left_ankle is not None and right_ankle is not None:
                    distances['ankle_separation'] = calculate_distance(
                        left_ankle, right_ankle
                    ) / torso_height
                
                # Hand separation
                if left_wrist is not None and right_wrist is not None:
                    distances['hand_separation'] = calculate_distance(
                        left_wrist, right_wrist
                    ) / torso_height
        
        return distances
    
    def process(self, pose: PoseResult) -> PoseFeatures:
        """
        Process pose result and compute all features.
        
        Args:
            pose: Raw pose estimation result
            
        Returns:
            Complete pose features for this frame
        """
        features = PoseFeatures()
        features.pose = pose
        features.timestamp = pose.timestamp
        features.frame_number = self.frame_count
        
        # Check if pose is valid
        if pose.confidence < 0.3 or len(pose.landmarks) < 20:
            features.is_valid = False
            self.frame_count += 1
            return features
        
        features.is_valid = True
        
        # Calculate time delta
        dt = pose.timestamp - self.prev_timestamp if self.prev_timestamp > 0 else 1/30
        dt = max(dt, 0.001)  # Prevent division by zero
        
        # Compute all features
        features.angles = self._compute_joint_angles(pose)
        features.symmetry = self._compute_symmetry(pose)
        features.motion = self._compute_motion(pose, dt)
        features.stability = self._compute_stability(features.motion)
        features.relative_distances = self._compute_relative_distances(pose)
        
        # Update history
        self.pose_history.append(pose)
        self.feature_history.append(features)
        self.prev_timestamp = pose.timestamp
        self.frame_count += 1
        
        return features
    
    def reset(self):
        """Reset engine state."""
        self.pose_history.clear()
        self.feature_history.clear()
        self.com_buffer.clear()
        self.joint_filters.clear()
        self.prev_timestamp = 0.0
        self.frame_count = 0
