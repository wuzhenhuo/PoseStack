"""
Math Utilities for Pose Analysis

Vector operations and geometric calculations used throughout the pipeline.
"""

import numpy as np
from typing import Tuple, Optional


def calculate_angle_3points(
    point_a: np.ndarray,
    point_b: np.ndarray,
    point_c: np.ndarray
) -> float:
    """
    Calculate the angle at point_b formed by points a-b-c.
    
    Args:
        point_a: First point coordinates [x, y, z] or [x, y]
        point_b: Vertex point coordinates (angle measured here)
        point_c: Third point coordinates
        
    Returns:
        Angle in degrees (0-180)
    """
    # Create vectors from b to a and b to c
    vector_ba = point_a - point_b
    vector_bc = point_c - point_b
    
    # Calculate dot product and magnitudes
    dot_product = np.dot(vector_ba, vector_bc)
    magnitude_ba = np.linalg.norm(vector_ba)
    magnitude_bc = np.linalg.norm(vector_bc)
    
    # Avoid division by zero
    if magnitude_ba == 0 or magnitude_bc == 0:
        return 0.0
    
    # Calculate angle using dot product formula
    cos_angle = np.clip(dot_product / (magnitude_ba * magnitude_bc), -1.0, 1.0)
    angle_radians = np.arccos(cos_angle)
    
    return np.degrees(angle_radians)


def calculate_distance(point_a: np.ndarray, point_b: np.ndarray) -> float:
    """
    Calculate Euclidean distance between two points.
    
    Args:
        point_a: First point coordinates
        point_b: Second point coordinates
        
    Returns:
        Distance between points
    """
    return float(np.linalg.norm(point_a - point_b))


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    """
    Normalize a vector to unit length.
    
    Args:
        vector: Input vector
        
    Returns:
        Normalized vector (or zero vector if input is zero)
    """
    magnitude = np.linalg.norm(vector)
    if magnitude == 0:
        return np.zeros_like(vector)
    return vector / magnitude


def calculate_velocity(
    current_pos: np.ndarray,
    previous_pos: np.ndarray,
    dt: float
) -> np.ndarray:
    """
    Calculate velocity vector between two positions.
    
    Args:
        current_pos: Current position
        previous_pos: Previous position
        dt: Time delta in seconds
        
    Returns:
        Velocity vector
    """
    if dt <= 0:
        return np.zeros_like(current_pos)
    return (current_pos - previous_pos) / dt


def calculate_acceleration(
    current_vel: np.ndarray,
    previous_vel: np.ndarray,
    dt: float
) -> np.ndarray:
    """
    Calculate acceleration vector from velocity change.
    
    Args:
        current_vel: Current velocity
        previous_vel: Previous velocity
        dt: Time delta in seconds
        
    Returns:
        Acceleration vector
    """
    if dt <= 0:
        return np.zeros_like(current_vel)
    return (current_vel - previous_vel) / dt


def weighted_centroid(
    points: np.ndarray,
    weights: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Calculate weighted centroid of points.
    
    Args:
        points: Array of points, shape (N, D)
        weights: Optional weights for each point
        
    Returns:
        Centroid coordinates
    """
    if weights is None:
        return np.mean(points, axis=0)
    
    weights = weights / np.sum(weights)  # Normalize weights
    return np.sum(points * weights[:, np.newaxis], axis=0)


def rotation_matrix_2d(angle_degrees: float) -> np.ndarray:
    """
    Create 2D rotation matrix.
    
    Args:
        angle_degrees: Rotation angle in degrees
        
    Returns:
        2x2 rotation matrix
    """
    angle_rad = np.radians(angle_degrees)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    return np.array([[cos_a, -sin_a], [sin_a, cos_a]])
