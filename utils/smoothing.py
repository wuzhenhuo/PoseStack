"""
Temporal Smoothing Utilities

Provides filters and smoothing algorithms for stable pose analysis.
Prevents label flickering and ensures temporal consistency.
"""

import numpy as np
from collections import deque
from typing import Any, Dict, Optional, List


class ExponentialSmoother:
    """
    Exponential moving average smoother for continuous values.
    
    Design: Uses exponential decay to blend new values with history,
    providing smooth transitions while remaining responsive to changes.
    """
    
    def __init__(self, alpha: float = 0.3):
        """
        Args:
            alpha: Smoothing factor (0-1). Higher = more responsive, lower = smoother
        """
        self.alpha = alpha
        self.value: Optional[np.ndarray] = None
    
    def update(self, new_value: np.ndarray) -> np.ndarray:
        """
        Update smoother with new value and return smoothed result.
        
        Args:
            new_value: New observation
            
        Returns:
            Smoothed value
        """
        if self.value is None:
            self.value = new_value.copy()
        else:
            self.value = self.alpha * new_value + (1 - self.alpha) * self.value
        return self.value.copy()
    
    def reset(self):
        """Reset smoother state."""
        self.value = None


class OneEuroFilter:
    """
    One Euro Filter for low-pass filtering with adaptive cutoff.
    
    Design: Combines speed and smoothness by adjusting the cutoff frequency
    based on signal speed. Provides smooth output for slow movements and
    responsive output for fast movements.
    
    Reference: Casiez et al., "1€ Filter: A Simple Speed-based Low-pass Filter"
    """
    
    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0
    ):
        """
        Args:
            min_cutoff: Minimum cutoff frequency
            beta: Speed coefficient (higher = more responsive)
            d_cutoff: Cutoff frequency for derivative
        """
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        
        self.x_prev: Optional[np.ndarray] = None
        self.dx_prev: Optional[np.ndarray] = None
        self.t_prev: Optional[float] = None
    
    def _alpha(self, cutoff: float, dt: float) -> float:
        """Calculate alpha for given cutoff and time delta."""
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)
    
    def update(self, x: np.ndarray, t: float) -> np.ndarray:
        """
        Update filter with new value.
        
        Args:
            x: New observation
            t: Current timestamp
            
        Returns:
            Filtered value
        """
        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            self.t_prev = t
            return x.copy()
        
        dt = t - self.t_prev
        if dt <= 0:
            return self.x_prev.copy()
        
        # Estimate derivative
        dx = (x - self.x_prev) / dt
        
        # Filter derivative
        alpha_d = self._alpha(self.d_cutoff, dt)
        dx_hat = alpha_d * dx + (1 - alpha_d) * self.dx_prev
        
        # Calculate adaptive cutoff
        speed = np.linalg.norm(dx_hat)
        cutoff = self.min_cutoff + self.beta * speed
        
        # Filter position
        alpha = self._alpha(cutoff, dt)
        x_hat = alpha * x + (1 - alpha) * self.x_prev
        
        # Update state
        self.x_prev = x_hat.copy()
        self.dx_prev = dx_hat.copy()
        self.t_prev = t
        
        return x_hat
    
    def reset(self):
        """Reset filter state."""
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None


class LabelSmoother:
    """
    Temporal smoother for discrete labels/states.
    
    Design: Prevents label flickering by requiring a minimum number
    of consistent observations before switching states.
    """
    
    def __init__(self, min_stable_frames: int = 5):
        """
        Args:
            min_stable_frames: Minimum frames required to confirm state change
        """
        self.min_stable_frames = min_stable_frames
        self.current_label: Optional[str] = None
        self.pending_label: Optional[str] = None
        self.pending_count: int = 0
    
    def update(self, new_label: str) -> str:
        """
        Update with new observation and return stable label.
        
        Args:
            new_label: New observed label
            
        Returns:
            Temporally stable label
        """
        if self.current_label is None:
            self.current_label = new_label
            return new_label
        
        if new_label == self.current_label:
            # Reset pending if we see current label
            self.pending_label = None
            self.pending_count = 0
            return self.current_label
        
        if new_label == self.pending_label:
            # Increment pending count
            self.pending_count += 1
            if self.pending_count >= self.min_stable_frames:
                # Transition to new label
                self.current_label = new_label
                self.pending_label = None
                self.pending_count = 0
                return self.current_label
        else:
            # New pending label
            self.pending_label = new_label
            self.pending_count = 1
        
        return self.current_label
    
    def reset(self):
        """Reset smoother state."""
        self.current_label = None
        self.pending_label = None
        self.pending_count = 0


class MovingWindowBuffer:
    """
    Fixed-size sliding window buffer for temporal analysis.
    
    Design: Maintains a fixed-size window of recent values,
    useful for computing temporal statistics and patterns.
    """
    
    def __init__(self, window_size: int):
        """
        Args:
            window_size: Maximum number of elements to keep
        """
        self.window_size = window_size
        self.buffer: deque = deque(maxlen=window_size)
    
    def add(self, value: Any):
        """Add value to buffer."""
        self.buffer.append(value)
    
    def get_values(self) -> List[Any]:
        """Get all values in buffer."""
        return list(self.buffer)
    
    def get_numpy(self) -> np.ndarray:
        """Get buffer as numpy array (assumes numeric values)."""
        if len(self.buffer) == 0:
            return np.array([])
        return np.array(list(self.buffer))
    
    def is_full(self) -> bool:
        """Check if buffer is at capacity."""
        return len(self.buffer) >= self.window_size
    
    def clear(self):
        """Clear buffer."""
        self.buffer.clear()
    
    def __len__(self) -> int:
        return len(self.buffer)


class ConfidenceAccumulator:
    """
    Accumulates confidence scores over time for stable detection.
    
    Design: Maintains running average of confidence with decay,
    useful for event detection requiring sustained high confidence.
    """
    
    def __init__(
        self,
        threshold: float = 0.7,
        decay: float = 0.9,
        min_duration: int = 3
    ):
        """
        Args:
            threshold: Confidence threshold for activation
            decay: Decay factor per frame when not reinforced
            min_duration: Minimum frames above threshold
        """
        self.threshold = threshold
        self.decay = decay
        self.min_duration = min_duration
        
        self.confidence: float = 0.0
        self.frames_above: int = 0
    
    def update(self, confidence: float) -> bool:
        """
        Update with new confidence value.
        
        Args:
            confidence: New confidence observation (0-1)
            
        Returns:
            True if event is confidently detected
        """
        # Blend new confidence with decayed history
        self.confidence = max(confidence, self.confidence * self.decay)
        
        if self.confidence >= self.threshold:
            self.frames_above += 1
        else:
            self.frames_above = 0
        
        return self.frames_above >= self.min_duration
    
    def reset(self):
        """Reset accumulator state."""
        self.confidence = 0.0
        self.frames_above = 0
