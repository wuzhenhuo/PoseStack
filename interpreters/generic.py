"""
Generic Platform Interpreter

Provides raw pose features and extensible API for custom integrations.
Serves as the foundation for building custom analysis layers.
"""

import numpy as np
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, field

from interpreters.base import BaseInterpreter, InterpreterResult
from core.feature_engine import PoseFeatures
from core.action_core import ActionState
from core.pose_estimator import LandmarkIndex


@dataclass
class RuleCondition:
    """A condition for rule-based detection."""
    feature_path: str  # e.g., "angles.left_knee"
    operator: str  # "lt", "gt", "eq", "between"
    value: Any
    value2: Optional[Any] = None  # For "between" operator


@dataclass
class CustomRule:
    """A custom detection rule."""
    name: str
    conditions: List[RuleCondition]
    require_all: bool = True  # AND vs OR logic
    cooldown_frames: int = 30
    last_triggered: int = -1000


@dataclass
class GenericResult(InterpreterResult):
    """Generic platform analysis result."""
    raw_features: Dict[str, Any] = field(default_factory=dict)
    triggered_rules: List[str] = field(default_factory=list)
    landmark_positions: Dict[str, List[float]] = field(default_factory=dict)


class GenericInterpreter(BaseInterpreter):
    """
    Generic platform interpreter for custom integrations.
    
    Features:
    - Exposes all raw pose features
    - Rule-based extension system
    - Clean API for external integration
    - Minimal processing overhead
    
    Design:
    Provides a foundation for building custom analysis pipelines
    without the assumptions of specific industry use cases.
    """
    
    def __init__(self):
        super().__init__("generic")
        
        # Custom rules
        self.custom_rules: List[CustomRule] = []
        
        # Rule trigger callbacks
        self.rule_callbacks: Dict[str, Callable] = {}
        
        # Feature buffer for external access
        self.latest_features: Optional[PoseFeatures] = None
        self.latest_action_state: Optional[ActionState] = None
    
    def add_rule(
        self,
        name: str,
        conditions: List[RuleCondition],
        require_all: bool = True,
        cooldown_frames: int = 30,
        callback: Optional[Callable] = None
    ):
        """
        Add a custom detection rule.
        
        Args:
            name: Unique rule name
            conditions: List of conditions to check
            require_all: True for AND logic, False for OR
            cooldown_frames: Minimum frames between triggers
            callback: Optional function to call when triggered
        """
        rule = CustomRule(
            name=name,
            conditions=conditions,
            require_all=require_all,
            cooldown_frames=cooldown_frames
        )
        self.custom_rules.append(rule)
        
        if callback:
            self.rule_callbacks[name] = callback
    
    def remove_rule(self, name: str) -> bool:
        """Remove a custom rule by name."""
        for i, rule in enumerate(self.custom_rules):
            if rule.name == name:
                self.custom_rules.pop(i)
                self.rule_callbacks.pop(name, None)
                return True
        return False
    
    def _get_feature_value(
        self,
        features: PoseFeatures,
        path: str
    ) -> Optional[float]:
        """
        Get a feature value by path.
        
        Supports paths like "angles.left_knee", "motion.com_speed", etc.
        """
        parts = path.split('.')
        
        obj = features
        for part in parts:
            if hasattr(obj, part):
                obj = getattr(obj, part)
            elif isinstance(obj, dict) and part in obj:
                obj = obj[part]
            else:
                return None
        
        if isinstance(obj, (int, float)):
            return float(obj)
        return None
    
    def _check_condition(
        self,
        condition: RuleCondition,
        features: PoseFeatures
    ) -> bool:
        """Check if a single condition is met."""
        value = self._get_feature_value(features, condition.feature_path)
        
        if value is None:
            return False
        
        if condition.operator == "lt":
            return value < condition.value
        elif condition.operator == "gt":
            return value > condition.value
        elif condition.operator == "eq":
            return abs(value - condition.value) < 0.01
        elif condition.operator == "between":
            return condition.value <= value <= condition.value2
        
        return False
    
    def _evaluate_rules(
        self,
        features: PoseFeatures,
        frame_number: int
    ) -> List[str]:
        """Evaluate all custom rules."""
        triggered = []
        
        for rule in self.custom_rules:
            # Check cooldown
            if frame_number - rule.last_triggered < rule.cooldown_frames:
                continue
            
            # Evaluate conditions
            results = [
                self._check_condition(cond, features)
                for cond in rule.conditions
            ]
            
            is_triggered = all(results) if rule.require_all else any(results)
            
            if is_triggered:
                rule.last_triggered = frame_number
                triggered.append(rule.name)
                
                # Call callback if registered
                callback = self.rule_callbacks.get(rule.name)
                if callback:
                    callback(features, rule.name)
        
        return triggered
    
    def _extract_landmark_positions(
        self,
        features: PoseFeatures
    ) -> Dict[str, List[float]]:
        """Extract all landmark positions as dictionary."""
        positions = {}
        
        for idx in LandmarkIndex:
            landmark = features.pose.landmarks.get(idx)
            if landmark:
                positions[idx.name.lower()] = [
                    landmark.x,
                    landmark.y,
                    landmark.z,
                    landmark.visibility
                ]
        
        return positions
    
    def _extract_raw_features(
        self,
        features: PoseFeatures,
        action_state: ActionState
    ) -> Dict[str, Any]:
        """Extract all features as flat dictionary."""
        return {
            # Pose confidence
            'pose_confidence': features.pose.confidence,
            'is_valid': features.is_valid,
            
            # Joint angles
            'angle_left_elbow': features.angles.left_elbow,
            'angle_right_elbow': features.angles.right_elbow,
            'angle_left_shoulder': features.angles.left_shoulder,
            'angle_right_shoulder': features.angles.right_shoulder,
            'angle_left_hip': features.angles.left_hip,
            'angle_right_hip': features.angles.right_hip,
            'angle_left_knee': features.angles.left_knee,
            'angle_right_knee': features.angles.right_knee,
            'angle_torso_lean': features.angles.torso_lean,
            
            # Symmetry
            'symmetry_overall': features.symmetry.overall,
            'symmetry_shoulder': features.symmetry.shoulder_height,
            'symmetry_hip': features.symmetry.hip_height,
            
            # Motion
            'motion_energy': features.motion.total_motion_energy,
            'motion_max_speed': features.motion.max_joint_speed,
            'motion_com_speed': features.motion.com_speed,
            
            # Stability
            'stability_position': features.stability.position_stability,
            'stability_smoothness': features.stability.smoothness_score,
            
            # Action state
            'motion_state': action_state.motion_state.value,
            'body_posture': action_state.body_posture.value,
            'motion_intensity': action_state.motion_intensity,
            'state_duration': action_state.state_duration,
            
            # Relative distances
            **{f'distance_{k}': v for k, v in features.relative_distances.items()}
        }
    
    def process(
        self,
        features: PoseFeatures,
        action_state: ActionState
    ) -> GenericResult:
        """Process pose features for generic platform output."""
        
        result = GenericResult(industry="generic")
        
        # Store for external access
        self.latest_features = features
        self.latest_action_state = action_state
        
        if not features.is_valid:
            result.status = "No pose detected"
            return result
        
        # Extract raw features
        raw_features = self._extract_raw_features(features, action_state)
        
        # Extract landmark positions
        landmark_positions = self._extract_landmark_positions(features)
        
        # Evaluate custom rules
        triggered_rules = self._evaluate_rules(features, features.frame_number)
        
        # Build result
        result.raw_features = raw_features
        result.triggered_rules = triggered_rules
        result.landmark_positions = landmark_positions
        
        result.status = f"Active | {len(triggered_rules)} rules triggered"
        
        # Show key metrics
        result.metrics = {
            'confidence': f"{features.pose.confidence:.2f}",
            'motion': f"{features.motion.total_motion_energy:.3f}",
            'stability': f"{features.stability.position_stability:.2f}",
            'rules': len(triggered_rules)
        }
        
        if triggered_rules:
            result.alerts = [f"Rule: {r}" for r in triggered_rules]
        
        result.confidence = features.pose.confidence
        
        return result
    
    def get_display_info(self) -> Dict[str, Any]:
        """Get display configuration for generic mode."""
        return {
            'color_scheme': {
                'primary': (200, 200, 200),  # Gray
                'secondary': (150, 150, 150),
                'alert': (100, 200, 255)  # Light blue
            },
            'metrics_position': 'right',
            'show_all_joints': True,
            'show_coordinates': True,
            'show_feature_values': True
        }
    
    def reset(self):
        """Reset generic interpreter state."""
        for rule in self.custom_rules:
            rule.last_triggered = -1000
        self.latest_features = None
        self.latest_action_state = None
    
    def get_export_data(self) -> Dict[str, Any]:
        """Get all available data for export."""
        data = {
            'rules': [
                {
                    'name': rule.name,
                    'conditions': [
                        {
                            'path': c.feature_path,
                            'operator': c.operator,
                            'value': c.value
                        }
                        for c in rule.conditions
                    ]
                }
                for rule in self.custom_rules
            ]
        }
        
        if self.latest_features:
            data['latest_features'] = self.latest_features.to_dict()
        
        if self.latest_action_state:
            data['latest_action_state'] = self.latest_action_state.to_dict()
        
        return data
    
    # Public API methods for external integration
    
    def get_joint_angle(self, joint_name: str) -> Optional[float]:
        """Get current angle for named joint."""
        if not self.latest_features:
            return None
        return getattr(self.latest_features.angles, joint_name, None)
    
    def get_joint_position(
        self,
        landmark: LandmarkIndex,
        normalized: bool = True
    ) -> Optional[np.ndarray]:
        """Get current position for landmark."""
        if not self.latest_features:
            return None
        
        landmarks = self.latest_features.pose.landmarks
        if landmark in landmarks:
            return landmarks[landmark].to_numpy()
        return None
    
    def get_motion_energy(self) -> float:
        """Get current motion energy."""
        if not self.latest_features:
            return 0.0
        return self.latest_features.motion.total_motion_energy
    
    def is_stable(self, threshold: float = 0.7) -> bool:
        """Check if pose is currently stable."""
        if not self.latest_features:
            return False
        return self.latest_features.stability.position_stability > threshold
