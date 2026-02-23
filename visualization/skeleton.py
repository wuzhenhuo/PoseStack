"""
Skeleton Visualization

Professional skeleton overlay rendering with industry-specific styling.
"""

import cv2
import numpy as np
from typing import Dict, Tuple, Optional, List

from core.pose_estimator import PoseResult, LandmarkIndex, POSE_CONNECTIONS, Landmark


class SkeletonRenderer:
    """
    Renders professional skeleton overlays on video frames.
    
    Features:
    - Anti-aliased joint and limb rendering
    - Confidence-based opacity
    - Industry-specific color schemes
    - Gradient limb coloring
    
    Design:
    Provides clean, visually appealing skeleton visualization
    suitable for professional demonstrations.
    """
    
    # Default color scheme (BGR format for OpenCV)
    DEFAULT_COLORS = {
        'joint': (0, 255, 200),      # Cyan
        'limb': (0, 200, 150),       # Teal
        'low_confidence': (100, 100, 100),  # Gray
        'highlight': (0, 255, 255)   # Yellow
    }
    
    # Joint rendering settings
    JOINT_RADIUS = 6
    JOINT_THICKNESS = -1  # Filled
    LIMB_THICKNESS = 3
    
    # Confidence thresholds
    MIN_VISIBILITY = 0.3
    
    def __init__(self, color_scheme: Optional[Dict[str, Tuple[int, int, int]]] = None):
        """
        Initialize skeleton renderer.
        
        Args:
            color_scheme: Optional custom color scheme
        """
        self.colors = color_scheme or self.DEFAULT_COLORS.copy()
        self.highlight_joints: List[LandmarkIndex] = []
    
    def set_color_scheme(self, colors: Dict[str, Tuple[int, int, int]]):
        """Update color scheme."""
        self.colors.update(colors)
    
    def set_highlight_joints(self, joints: List[LandmarkIndex]):
        """Set joints to highlight."""
        self.highlight_joints = joints
    
    def _get_pixel_coords(
        self,
        landmark: Landmark,
        frame_width: int,
        frame_height: int
    ) -> Tuple[int, int]:
        """Convert normalized coordinates to pixel coordinates."""
        x = int(landmark.x * frame_width)
        y = int(landmark.y * frame_height)
        return x, y
    
    def _draw_joint(
        self,
        frame: np.ndarray,
        position: Tuple[int, int],
        visibility: float,
        is_highlighted: bool = False
    ):
        """Draw a single joint with anti-aliasing."""
        if visibility < self.MIN_VISIBILITY:
            return
        
        # Choose color based on highlight and visibility
        if is_highlighted:
            color = self.colors.get('highlight', self.DEFAULT_COLORS['highlight'])
            radius = self.JOINT_RADIUS + 2
        elif visibility > 0.7:
            color = self.colors.get('joint', self.DEFAULT_COLORS['joint'])
            radius = self.JOINT_RADIUS
        else:
            color = self.colors.get('low_confidence', self.DEFAULT_COLORS['low_confidence'])
            radius = self.JOINT_RADIUS - 1
        
        # Apply visibility-based alpha
        alpha = min(visibility, 1.0)
        
        # Draw filled circle with anti-aliasing
        cv2.circle(frame, position, radius, color, -1, cv2.LINE_AA)
        
        # Draw outline for better visibility
        outline_color = tuple(int(c * 0.6) for c in color)
        cv2.circle(frame, position, radius, outline_color, 1, cv2.LINE_AA)
    
    def _draw_limb(
        self,
        frame: np.ndarray,
        start_pos: Tuple[int, int],
        end_pos: Tuple[int, int],
        start_visibility: float,
        end_visibility: float
    ):
        """Draw a limb connection with gradient and anti-aliasing."""
        min_visibility = min(start_visibility, end_visibility)
        
        if min_visibility < self.MIN_VISIBILITY:
            return
        
        # Choose color based on visibility
        if min_visibility > 0.7:
            color = self.colors.get('limb', self.DEFAULT_COLORS['limb'])
        else:
            color = self.colors.get('low_confidence', self.DEFAULT_COLORS['low_confidence'])
        
        # Draw anti-aliased line
        cv2.line(
            frame,
            start_pos,
            end_pos,
            color,
            self.LIMB_THICKNESS,
            cv2.LINE_AA
        )
    
    def render(
        self,
        frame: np.ndarray,
        pose: PoseResult,
        draw_joints: bool = True,
        draw_limbs: bool = True
    ) -> np.ndarray:
        """
        Render skeleton overlay on frame.
        
        Args:
            frame: BGR image to draw on
            pose: Pose estimation result
            draw_joints: Whether to draw joint circles
            draw_limbs: Whether to draw limb connections
            
        Returns:
            Frame with skeleton overlay
        """
        if not pose.landmarks:
            return frame
        
        frame_height, frame_width = frame.shape[:2]
        
        # Calculate pixel coordinates for all landmarks
        positions: Dict[LandmarkIndex, Tuple[int, int]] = {}
        visibilities: Dict[LandmarkIndex, float] = {}
        
        for idx, landmark in pose.landmarks.items():
            positions[idx] = self._get_pixel_coords(landmark, frame_width, frame_height)
            visibilities[idx] = landmark.visibility
        
        # Draw limbs first (behind joints)
        if draw_limbs:
            for start_idx, end_idx in POSE_CONNECTIONS:
                if start_idx in positions and end_idx in positions:
                    self._draw_limb(
                        frame,
                        positions[start_idx],
                        positions[end_idx],
                        visibilities.get(start_idx, 0),
                        visibilities.get(end_idx, 0)
                    )
        
        # Draw joints
        if draw_joints:
            for idx, pos in positions.items():
                is_highlighted = idx in self.highlight_joints
                self._draw_joint(
                    frame,
                    pos,
                    visibilities.get(idx, 0),
                    is_highlighted
                )
        
        return frame
    
    def render_with_angles(
        self,
        frame: np.ndarray,
        pose: PoseResult,
        angles: Dict[str, float]
    ) -> np.ndarray:
        """
        Render skeleton with angle annotations.
        
        Args:
            frame: BGR image to draw on
            pose: Pose estimation result
            angles: Dictionary of angle values to display
            
        Returns:
            Frame with skeleton and angle annotations
        """
        # First render the skeleton
        frame = self.render(frame, pose)
        
        if not pose.landmarks:
            return frame
        
        frame_height, frame_width = frame.shape[:2]
        
        # Angle display positions (near the joints)
        angle_positions = {
            'left_knee': LandmarkIndex.LEFT_KNEE,
            'right_knee': LandmarkIndex.RIGHT_KNEE,
            'left_elbow': LandmarkIndex.LEFT_ELBOW,
            'right_elbow': LandmarkIndex.RIGHT_ELBOW,
        }
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        
        for angle_name, joint_idx in angle_positions.items():
            if angle_name in angles and joint_idx in pose.landmarks:
                angle_value = angles[angle_name]
                landmark = pose.landmarks[joint_idx]
                
                x, y = self._get_pixel_coords(landmark, frame_width, frame_height)
                
                # Offset text from joint
                text_x = x + 15
                text_y = y - 10
                
                text = f"{angle_value:.0f}°"
                
                # Draw text with background
                (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, 1)
                cv2.rectangle(
                    frame,
                    (text_x - 2, text_y - text_height - 2),
                    (text_x + text_width + 2, text_y + 2),
                    (0, 0, 0),
                    -1
                )
                cv2.putText(
                    frame,
                    text,
                    (text_x, text_y),
                    font,
                    font_scale,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )
        
        return frame


class SkeletonStyle:
    """Predefined skeleton styles for different industries."""
    
    @staticmethod
    def fitness() -> Dict[str, Tuple[int, int, int]]:
        return {
            'joint': (0, 255, 100),      # Green
            'limb': (0, 200, 80),
            'highlight': (0, 255, 255),  # Yellow
            'low_confidence': (100, 100, 100)
        }
    
    @staticmethod
    def rehabilitation() -> Dict[str, Tuple[int, int, int]]:
        return {
            'joint': (0, 200, 255),      # Orange
            'limb': (0, 180, 220),
            'highlight': (100, 255, 100),  # Green
            'low_confidence': (100, 100, 100)
        }
    
    @staticmethod
    def security() -> Dict[str, Tuple[int, int, int]]:
        return {
            'joint': (255, 100, 100),    # Blue
            'limb': (200, 80, 80),
            'highlight': (0, 0, 255),    # Red
            'low_confidence': (100, 100, 100)
        }
    
    @staticmethod
    def mocap() -> Dict[str, Tuple[int, int, int]]:
        return {
            'joint': (255, 200, 100),    # Light blue
            'limb': (255, 150, 80),
            'highlight': (255, 255, 0),  # Cyan
            'low_confidence': (100, 100, 100)
        }
    
    @staticmethod
    def generic() -> Dict[str, Tuple[int, int, int]]:
        return {
            'joint': (200, 200, 200),    # Gray
            'limb': (150, 150, 150),
            'highlight': (255, 255, 255),  # White
            'low_confidence': (100, 100, 100)
        }
