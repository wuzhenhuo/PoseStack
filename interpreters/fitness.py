"""
Fitness Interpreter

Analyzes poses for fitness and exercise applications.
Detects exercises, counts repetitions, and evaluates form.
"""

import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from collections import deque

from interpreters.base import BaseInterpreter, InterpreterResult
from core.feature_engine import PoseFeatures
from core.action_core import ActionState, MotionState
from utils.smoothing import LabelSmoother


class Exercise(Enum):
    """Recognized exercise types."""
    NONE = "none"
    SQUAT = "squat"
    LUNGE = "lunge"
    ARM_RAISE = "arm_raise"
    SHOULDER_PRESS = "shoulder_press"
    JUMPING_JACK = "jumping_jack"


class ExercisePhase(Enum):
    """Phase within an exercise repetition."""
    NEUTRAL = "neutral"
    ECCENTRIC = "eccentric"  # Lowering/extending
    CONCENTRIC = "concentric"  # Raising/contracting
    HOLD = "hold"


@dataclass
class ExerciseState:
    """Current state of exercise detection."""
    exercise: Exercise = Exercise.NONE
    phase: ExercisePhase = ExercisePhase.NEUTRAL
    rep_count: int = 0
    current_rom: float = 0.0  # Current range of motion
    max_rom: float = 0.0  # Maximum ROM this set
    min_rom: float = 180.0  # Minimum ROM this set
    form_score: float = 100.0  # 0-100 form quality
    symmetry_score: float = 100.0  # 0-100 symmetry


@dataclass
class FitnessResult(InterpreterResult):
    """Fitness-specific analysis result."""
    exercise: Exercise = Exercise.NONE
    phase: ExercisePhase = ExercisePhase.NEUTRAL
    rep_count: int = 0
    rom_percentage: float = 0.0
    form_score: float = 100.0
    symmetry_score: float = 100.0
    form_feedback: List[str] = field(default_factory=list)


class FitnessInterpreter(BaseInterpreter):
    """
    Fitness analysis interpreter for exercise detection and evaluation.
    
    Features:
    - Exercise detection (squat, lunge, arm raise, shoulder press)
    - Repetition counting with peak detection
    - Range of motion evaluation
    - Form quality feedback
    - Left-right symmetry scoring
    
    Design:
    Uses joint angles to identify exercise types and track phases.
    Rep counting uses peak detection on the primary angle for each exercise.
    """
    
    # Exercise detection thresholds
    SQUAT_KNEE_THRESHOLD = 120  # Knee angle below this = squat position
    LUNGE_KNEE_THRESHOLD = 110
    ARM_RAISE_SHOULDER_THRESHOLD = 120  # Shoulder angle above this = raised
    SHOULDER_PRESS_ELBOW_THRESHOLD = 140
    
    # Form quality thresholds
    GOOD_SYMMETRY_THRESHOLD = 0.15
    
    def __init__(self):
        super().__init__("fitness")
        
        self.state = ExerciseState()
        
        # Labels smoother for exercise type stability
        self.exercise_smoother = LabelSmoother(min_stable_frames=10)
        
        # Angle history for peak detection
        self.primary_angle_history: deque = deque(maxlen=60)
        self.angle_derivative_history: deque = deque(maxlen=30)
        
        # Rep detection state
        self.looking_for_peak = True
        self.last_peak_value = 0.0
        self.last_valley_value = 180.0
        
        # Form feedback
        self.form_issues: Dict[str, int] = {}
    
    def _detect_exercise(self, features: PoseFeatures) -> Exercise:
        """
        Detect which exercise is being performed.
        
        Uses joint angles to identify exercise patterns.
        """
        angles = features.angles
        distances = features.relative_distances
        
        # Check for squat: both knees bent significantly
        avg_knee = (angles.left_knee + angles.right_knee) / 2
        if avg_knee < self.SQUAT_KNEE_THRESHOLD:
            return Exercise.SQUAT
        
        # Check for lunge: one knee bent, leg separation
        ankle_sep = distances.get('ankle_separation', 0)
        if (angles.left_knee < self.LUNGE_KNEE_THRESHOLD or 
            angles.right_knee < self.LUNGE_KNEE_THRESHOLD) and ankle_sep > 0.5:
            return Exercise.LUNGE
        
        # Check for arm raise: shoulders elevated
        avg_shoulder = (angles.left_shoulder + angles.right_shoulder) / 2
        if avg_shoulder > self.ARM_RAISE_SHOULDER_THRESHOLD:
            # Distinguish between arm raise and shoulder press
            avg_elbow = (angles.left_elbow + angles.right_elbow) / 2
            if avg_elbow > self.SHOULDER_PRESS_ELBOW_THRESHOLD:
                return Exercise.SHOULDER_PRESS
            else:
                return Exercise.ARM_RAISE
        
        # Check for jumping jack: arms and legs spread
        hand_sep = distances.get('hand_separation', 0)
        if hand_sep > 1.5 and ankle_sep > 0.8:
            return Exercise.JUMPING_JACK
        
        return Exercise.NONE
    
    def _get_primary_angle(self, exercise: Exercise, features: PoseFeatures) -> float:
        """
        Get the primary tracking angle for the current exercise.
        """
        angles = features.angles
        
        if exercise == Exercise.SQUAT:
            return (angles.left_knee + angles.right_knee) / 2
        elif exercise == Exercise.LUNGE:
            return min(angles.left_knee, angles.right_knee)
        elif exercise in (Exercise.ARM_RAISE, Exercise.SHOULDER_PRESS):
            return (angles.left_shoulder + angles.right_shoulder) / 2
        elif exercise == Exercise.JUMPING_JACK:
            return (angles.left_shoulder + angles.right_shoulder) / 2
        
        return 0.0
    
    def _update_phase(self, angle: float, exercise: Exercise) -> ExercisePhase:
        """
        Determine current exercise phase based on angle history.
        """
        if len(self.primary_angle_history) < 5:
            return ExercisePhase.NEUTRAL
        
        recent_angles = list(self.primary_angle_history)[-5:]
        avg_derivative = np.mean(np.diff(recent_angles))
        
        # For leg exercises, decreasing angle = eccentric (going down)
        # For arm exercises, increasing angle = concentric (going up)
        
        if exercise in (Exercise.SQUAT, Exercise.LUNGE):
            if avg_derivative < -1:
                return ExercisePhase.ECCENTRIC
            elif avg_derivative > 1:
                return ExercisePhase.CONCENTRIC
        else:
            if avg_derivative > 1:
                return ExercisePhase.ECCENTRIC  # Arms raising
            elif avg_derivative < -1:
                return ExercisePhase.CONCENTRIC  # Arms lowering
        
        if abs(avg_derivative) < 0.5:
            return ExercisePhase.HOLD
        
        return ExercisePhase.NEUTRAL
    
    def _count_reps(self, angle: float, exercise: Exercise) -> bool:
        """
        Count repetitions using peak detection.
        
        Returns True if a new rep was counted.
        """
        if len(self.primary_angle_history) < 10:
            return False
        
        # Different exercises have different rep patterns
        if exercise in (Exercise.SQUAT, Exercise.LUNGE):
            # Rep counted when coming up from bottom (valley to peak)
            if self.looking_for_peak:
                if angle > self.last_valley_value + 20:
                    self.looking_for_peak = False
                    self.last_peak_value = angle
                    return True
            else:
                if angle < self.last_peak_value - 20:
                    self.looking_for_peak = True
                    self.last_valley_value = angle
        
        elif exercise in (Exercise.ARM_RAISE, Exercise.SHOULDER_PRESS, Exercise.JUMPING_JACK):
            # Rep counted when arms come back down (peak to valley)
            if self.looking_for_peak:
                if angle > self.last_valley_value + 30:
                    self.looking_for_peak = False
                    self.last_peak_value = angle
            else:
                if angle < self.last_peak_value - 30:
                    self.looking_for_peak = True
                    self.last_valley_value = angle
                    return True
        
        return False
    
    def _evaluate_form(
        self,
        features: PoseFeatures,
        exercise: Exercise
    ) -> tuple[float, List[str]]:
        """
        Evaluate exercise form quality.
        
        Returns (score, list of feedback messages).
        """
        feedback = []
        score = 100.0
        angles = features.angles
        symmetry = features.symmetry
        
        # Check general symmetry
        if symmetry.overall > self.GOOD_SYMMETRY_THRESHOLD:
            score -= 10
            feedback.append("Maintain body symmetry")
        
        if exercise == Exercise.SQUAT:
            # Check knee alignment
            knee_diff = abs(angles.left_knee - angles.right_knee)
            if knee_diff > 15:
                score -= 15
                feedback.append("Keep knees evenly bent")
            
            # Check torso lean
            if angles.torso_lean > 45:
                score -= 10
                feedback.append("Keep torso more upright")
        
        elif exercise == Exercise.LUNGE:
            # Front knee shouldn't go past 90 degrees
            front_knee = min(angles.left_knee, angles.right_knee)
            if front_knee < 70:
                score -= 15
                feedback.append("Don't over-bend front knee")
        
        elif exercise in (Exercise.ARM_RAISE, Exercise.SHOULDER_PRESS):
            # Check arm symmetry
            arm_diff = abs(angles.left_shoulder - angles.right_shoulder)
            if arm_diff > 20:
                score -= 15
                feedback.append("Raise both arms equally")
            
            elbow_diff = abs(angles.left_elbow - angles.right_elbow)
            if elbow_diff > 20:
                score -= 10
                feedback.append("Keep elbows aligned")
        
        return max(score, 0), feedback
    
    def process(
        self,
        features: PoseFeatures,
        action_state: ActionState
    ) -> FitnessResult:
        """Process pose features for fitness analysis."""
        
        result = FitnessResult(industry="fitness")
        
        if not features.is_valid:
            result.status = "No pose detected"
            return result
        
        # Detect exercise with smoothing
        raw_exercise = self._detect_exercise(features)
        smoothed_name = self.exercise_smoother.update(raw_exercise.value)
        current_exercise = Exercise(smoothed_name)
        
        # If exercise changed, reset rep counter
        if current_exercise != self.state.exercise:
            self.state.rep_count = 0
            self.state.max_rom = 0.0
            self.state.min_rom = 180.0
            self.primary_angle_history.clear()
            self.looking_for_peak = True
        
        self.state.exercise = current_exercise
        
        # Get primary tracking angle
        primary_angle = self._get_primary_angle(current_exercise, features)
        self.primary_angle_history.append(primary_angle)
        
        # Update exercise phase
        self.state.phase = self._update_phase(primary_angle, current_exercise)
        
        # Count reps
        if self._count_reps(primary_angle, current_exercise):
            self.state.rep_count += 1
        
        # Track ROM
        self.state.current_rom = primary_angle
        self.state.max_rom = max(self.state.max_rom, primary_angle)
        self.state.min_rom = min(self.state.min_rom, primary_angle)
        
        # Calculate ROM percentage (0-100)
        rom_range = self.state.max_rom - self.state.min_rom
        rom_percentage = min(rom_range / 90 * 100, 100) if rom_range > 0 else 0
        
        # Evaluate form
        form_score, form_feedback = self._evaluate_form(features, current_exercise)
        self.state.form_score = form_score
        
        # Symmetry score
        symmetry_score = (1 - features.symmetry.overall) * 100
        self.state.symmetry_score = symmetry_score
        
        # Build result
        result.exercise = current_exercise
        result.phase = self.state.phase
        result.rep_count = self.state.rep_count
        result.rom_percentage = rom_percentage
        result.form_score = form_score
        result.symmetry_score = symmetry_score
        result.form_feedback = form_feedback
        
        if current_exercise == Exercise.NONE:
            result.status = "Ready - Start exercising"
        else:
            result.status = f"{current_exercise.value.replace('_', ' ').title()} - Rep {self.state.rep_count}"
        
        result.metrics = {
            'exercise': current_exercise.value,
            'reps': self.state.rep_count,
            'rom': f"{rom_percentage:.0f}%",
            'form': f"{form_score:.0f}%",
            'symmetry': f"{symmetry_score:.0f}%"
        }
        
        if form_feedback:
            result.alerts = form_feedback
        
        result.confidence = features.pose.confidence
        
        return result
    
    def get_display_info(self) -> Dict[str, Any]:
        """Get display configuration for fitness mode."""
        return {
            'color_scheme': {
                'primary': (0, 200, 100),  # Green
                'secondary': (0, 150, 200),  # Cyan
                'alert': (0, 100, 255)  # Orange
            },
            'metrics_position': 'right',
            'show_rep_counter': True,
            'show_rom_bar': True,
            'show_form_score': True
        }
    
    def reset(self):
        """Reset fitness interpreter state."""
        self.state = ExerciseState()
        self.exercise_smoother.reset()
        self.primary_angle_history.clear()
        self.looking_for_peak = True
        self.last_peak_value = 0.0
        self.last_valley_value = 180.0
        self.form_issues.clear()
    
    def get_export_data(self) -> Dict[str, Any]:
        """Get fitness session data for export."""
        return {
            'total_reps': self.state.rep_count,
            'exercise': self.state.exercise.value,
            'max_rom': self.state.max_rom,
            'min_rom': self.state.min_rom,
            'avg_form_score': self.state.form_score,
            'avg_symmetry_score': self.state.symmetry_score
        }
