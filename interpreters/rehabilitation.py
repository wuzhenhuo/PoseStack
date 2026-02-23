"""
Rehabilitation Interpreter

Analyzes poses for physical therapy and rehabilitation applications.
Tracks range of motion over time, movement smoothness, and consistency.
"""

import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
import time

from interpreters.base import BaseInterpreter, InterpreterResult
from core.feature_engine import PoseFeatures
from core.action_core import ActionState
from utils.smoothing import MovingWindowBuffer


class RehabMovement(Enum):
    """Types of rehabilitation movements."""
    NONE = "none"
    SHOULDER_FLEXION = "shoulder_flexion"
    SHOULDER_ABDUCTION = "shoulder_abduction"
    ELBOW_FLEXION = "elbow_flexion"
    HIP_FLEXION = "hip_flexion"
    KNEE_FLEXION = "knee_flexion"
    TRUNK_ROTATION = "trunk_rotation"
    GENERAL_MOBILITY = "general_mobility"


@dataclass
class JointROMHistory:
    """Tracks range of motion for a single joint over time."""
    joint_name: str = ""
    measurements: List[float] = field(default_factory=list)
    timestamps: List[float] = field(default_factory=list)
    
    @property
    def current(self) -> float:
        return self.measurements[-1] if self.measurements else 0.0
    
    @property
    def max_rom(self) -> float:
        return max(self.measurements) if self.measurements else 0.0
    
    @property
    def min_rom(self) -> float:
        return min(self.measurements) if self.measurements else 0.0
    
    @property
    def trend(self) -> float:
        """Calculate ROM trend (positive = improving)."""
        if len(self.measurements) < 10:
            return 0.0
        recent = np.mean(self.measurements[-10:])
        earlier = np.mean(self.measurements[:10])
        return recent - earlier


@dataclass
class RehabResult(InterpreterResult):
    """Rehabilitation-specific analysis result."""
    movement: RehabMovement = RehabMovement.NONE
    joint_roms: Dict[str, float] = field(default_factory=dict)
    smoothness_score: float = 0.0
    consistency_score: float = 0.0
    session_duration: float = 0.0
    movement_count: int = 0
    progress_notes: List[str] = field(default_factory=list)


class RehabilitationInterpreter(BaseInterpreter):
    """
    Rehabilitation analysis interpreter for physical therapy.
    
    Features:
    - Movement type detection
    - Joint range of motion tracking over time
    - Movement smoothness measurement (jerk-based)
    - Consistency scoring
    - Session summary and export
    
    Design:
    Focuses on clinical measurements useful for therapy progress tracking.
    Prioritizes accuracy and reproducibility over real-time performance.
    """
    
    def __init__(self):
        super().__init__("rehabilitation")
        
        # ROM tracking for each joint
        self.rom_history: Dict[str, JointROMHistory] = {
            'left_shoulder': JointROMHistory(joint_name='left_shoulder'),
            'right_shoulder': JointROMHistory(joint_name='right_shoulder'),
            'left_elbow': JointROMHistory(joint_name='left_elbow'),
            'right_elbow': JointROMHistory(joint_name='right_elbow'),
            'left_hip': JointROMHistory(joint_name='left_hip'),
            'right_hip': JointROMHistory(joint_name='right_hip'),
            'left_knee': JointROMHistory(joint_name='left_knee'),
            'right_knee': JointROMHistory(joint_name='right_knee')
        }
        
        # Smoothness tracking
        self.smoothness_buffer = MovingWindowBuffer(30)
        
        # Session tracking
        self.session_start_time: Optional[float] = None
        self.movement_count = 0
        self.current_movement = RehabMovement.NONE
        
        # Movement detection
        self.prev_rom_values: Dict[str, float] = {}
        self.movement_threshold = 5.0  # Degrees of change to count as movement
    
    def _detect_movement(self, features: PoseFeatures) -> RehabMovement:
        """
        Detect type of rehabilitation movement being performed.
        """
        angles = features.angles
        motion = features.motion.total_motion_energy
        
        if motion < 0.01:
            return RehabMovement.NONE
        
        # Calculate angle changes
        shoulder_activity = abs(angles.left_shoulder - 90) + abs(angles.right_shoulder - 90)
        elbow_activity = abs(angles.left_elbow - 90) + abs(angles.right_elbow - 90)
        hip_activity = abs(angles.left_hip - 90) + abs(angles.right_hip - 90)
        knee_activity = abs(angles.left_knee - 180) + abs(angles.right_knee - 180)
        
        # Find dominant movement
        activities = {
            RehabMovement.SHOULDER_FLEXION: shoulder_activity,
            RehabMovement.ELBOW_FLEXION: elbow_activity,
            RehabMovement.HIP_FLEXION: hip_activity,
            RehabMovement.KNEE_FLEXION: knee_activity
        }
        
        max_activity = max(activities.values())
        if max_activity > 20:
            for movement, activity in activities.items():
                if activity == max_activity:
                    return movement
        
        return RehabMovement.GENERAL_MOBILITY
    
    def _update_rom_history(self, features: PoseFeatures):
        """Update ROM measurements for all tracked joints."""
        angles = features.angles
        timestamp = features.timestamp
        
        angle_map = {
            'left_shoulder': angles.left_shoulder,
            'right_shoulder': angles.right_shoulder,
            'left_elbow': angles.left_elbow,
            'right_elbow': angles.right_elbow,
            'left_hip': angles.left_hip,
            'right_hip': angles.right_hip,
            'left_knee': angles.left_knee,
            'right_knee': angles.right_knee
        }
        
        for joint_name, angle in angle_map.items():
            history = self.rom_history[joint_name]
            history.measurements.append(angle)
            history.timestamps.append(timestamp)
            
            # Limit history size
            if len(history.measurements) > 1000:
                history.measurements = history.measurements[-500:]
                history.timestamps = history.timestamps[-500:]
    
    def _calculate_smoothness(self, features: PoseFeatures) -> float:
        """
        Calculate movement smoothness score.
        
        Uses jerk (derivative of acceleration) as smoothness metric.
        Lower jerk = smoother movement.
        """
        smoothness = features.stability.smoothness_score
        self.smoothness_buffer.add(smoothness)
        
        if len(self.smoothness_buffer) < 5:
            return 1.0
        
        return np.mean(self.smoothness_buffer.get_numpy())
    
    def _calculate_consistency(self) -> float:
        """
        Calculate movement consistency score.
        
        Based on variance in ROM values over time.
        """
        if not self.rom_history:
            return 1.0
        
        variances = []
        for history in self.rom_history.values():
            if len(history.measurements) > 10:
                var = np.var(history.measurements[-30:])
                variances.append(var)
        
        if not variances:
            return 1.0
        
        avg_variance = np.mean(variances)
        # Map variance to 0-1 score (lower variance = higher consistency)
        consistency = 1.0 / (1.0 + avg_variance / 100)
        return consistency
    
    def _count_movements(self, features: PoseFeatures):
        """Count discrete movement repetitions."""
        angles = features.angles
        
        angle_values = {
            'left_shoulder': angles.left_shoulder,
            'right_shoulder': angles.right_shoulder,
            'left_elbow': angles.left_elbow,
            'right_elbow': angles.right_elbow,
            'left_knee': angles.left_knee,
            'right_knee': angles.right_knee
        }
        
        for joint, value in angle_values.items():
            prev_value = self.prev_rom_values.get(joint, value)
            if abs(value - prev_value) > self.movement_threshold:
                self.movement_count += 1
                break
        
        self.prev_rom_values = angle_values
    
    def _generate_progress_notes(self) -> List[str]:
        """Generate clinical progress notes."""
        notes = []
        
        for joint_name, history in self.rom_history.items():
            trend = history.trend
            if trend > 5:
                notes.append(f"{joint_name.replace('_', ' ').title()}: ROM improving (+{trend:.1f}°)")
            elif trend < -5:
                notes.append(f"{joint_name.replace('_', ' ').title()}: ROM decreasing ({trend:.1f}°)")
        
        return notes
    
    def process(
        self,
        features: PoseFeatures,
        action_state: ActionState
    ) -> RehabResult:
        """Process pose features for rehabilitation analysis."""
        
        result = RehabResult(industry="rehabilitation")
        
        if self.session_start_time is None:
            self.session_start_time = features.timestamp
        
        if not features.is_valid:
            result.status = "Position not detected"
            return result
        
        # Detect movement type
        movement = self._detect_movement(features)
        self.current_movement = movement
        
        # Update ROM history
        self._update_rom_history(features)
        
        # Count movements
        self._count_movements(features)
        
        # Calculate metrics
        smoothness = self._calculate_smoothness(features)
        consistency = self._calculate_consistency()
        
        # Session duration
        session_duration = features.timestamp - self.session_start_time
        
        # Build current ROM values
        current_roms = {
            name: history.current
            for name, history in self.rom_history.items()
        }
        
        # Progress notes
        progress_notes = self._generate_progress_notes()
        
        # Build result
        result.movement = movement
        result.joint_roms = current_roms
        result.smoothness_score = smoothness * 100
        result.consistency_score = consistency * 100
        result.session_duration = session_duration
        result.movement_count = self.movement_count
        result.progress_notes = progress_notes
        
        if movement == RehabMovement.NONE:
            result.status = "Ready - Begin exercise"
        else:
            result.status = f"{movement.value.replace('_', ' ').title()}"
        
        result.metrics = {
            'movement': movement.value,
            'duration': f"{session_duration:.0f}s",
            'movements': self.movement_count,
            'smoothness': f"{smoothness * 100:.0f}%",
            'consistency': f"{consistency * 100:.0f}%"
        }
        
        # Show ROM values for active joints
        if movement != RehabMovement.NONE:
            result.metrics['shoulder_rom'] = f"L:{current_roms['left_shoulder']:.0f}° R:{current_roms['right_shoulder']:.0f}°"
            result.metrics['knee_rom'] = f"L:{current_roms['left_knee']:.0f}° R:{current_roms['right_knee']:.0f}°"
        
        result.confidence = features.pose.confidence
        
        return result
    
    def get_display_info(self) -> Dict[str, Any]:
        """Get display configuration for rehabilitation mode."""
        return {
            'color_scheme': {
                'primary': (200, 150, 0),  # Yellow-orange
                'secondary': (150, 200, 100),  # Light green
                'alert': (0, 150, 255)  # Orange
            },
            'metrics_position': 'right',
            'show_rom_chart': True,
            'show_smoothness_indicator': True,
            'show_session_timer': True
        }
    
    def reset(self):
        """Reset rehabilitation interpreter state."""
        for history in self.rom_history.values():
            history.measurements.clear()
            history.timestamps.clear()
        
        self.smoothness_buffer.clear()
        self.session_start_time = None
        self.movement_count = 0
        self.current_movement = RehabMovement.NONE
        self.prev_rom_values.clear()
    
    def get_export_data(self) -> Dict[str, Any]:
        """Get rehabilitation session data for clinical export."""
        session_duration = 0
        if self.session_start_time:
            session_duration = time.time() - self.session_start_time
        
        rom_summary = {}
        for joint_name, history in self.rom_history.items():
            if history.measurements:
                rom_summary[joint_name] = {
                    'min': history.min_rom,
                    'max': history.max_rom,
                    'current': history.current,
                    'trend': history.trend,
                    'measurement_count': len(history.measurements)
                }
        
        return {
            'session_duration_seconds': session_duration,
            'total_movements': self.movement_count,
            'rom_summary': rom_summary,
            'notes': self._generate_progress_notes()
        }
