"""
UI Controller

Handles keyboard input and mode switching.
"""

from enum import IntEnum
from typing import Dict, Callable, Optional
from dataclasses import dataclass


class IndustryMode(IntEnum):
    """Available industry modes."""
    FITNESS = 1
    REHABILITATION = 2
    SECURITY = 3
    MOCAP = 4
    GENERIC = 5


@dataclass
class UIState:
    """Current UI state."""
    current_mode: IndustryMode = IndustryMode.FITNESS
    is_recording: bool = False
    is_paused: bool = False
    show_skeleton: bool = True
    show_metrics: bool = True
    show_angles: bool = False


class UIController:
    """
    UI controller for keyboard input and mode management.
    
    Keyboard Controls:
    - 1-5: Switch industry mode
    - R: Toggle recording
    - P: Pause/resume
    - S: Toggle skeleton display
    - M: Toggle metrics display
    - A: Toggle angle display
    - Q/ESC: Quit
    """
    
    # Key mappings (OpenCV key codes)
    KEY_Q = ord('q')
    KEY_ESC = 27
    KEY_R = ord('r')
    KEY_P = ord('p')
    KEY_S = ord('s')
    KEY_M = ord('m')
    KEY_A = ord('a')
    KEY_1 = ord('1')
    KEY_2 = ord('2')
    KEY_3 = ord('3')
    KEY_4 = ord('4')
    KEY_5 = ord('5')
    KEY_SPACE = 32
    
    def __init__(self):
        """Initialize UI controller."""
        self.state = UIState()
        self.should_quit = False
        
        # Mode change callbacks
        self.on_mode_change: Optional[Callable[[IndustryMode], None]] = None
        self.on_recording_toggle: Optional[Callable[[bool], None]] = None
    
    def handle_key(self, key: int) -> bool:
        """
        Handle keyboard input.
        
        Args:
            key: Key code from cv2.waitKey()
            
        Returns:
            True if key was handled
        """
        if key == -1:
            return False
        
        # Quit
        if key in (self.KEY_Q, self.KEY_ESC):
            self.should_quit = True
            return True
        
        # Mode switching
        if ord('1') <= key <= ord('5'):
            new_mode = IndustryMode(key - ord('0'))
            if new_mode != self.state.current_mode:
                self.state.current_mode = new_mode
                if self.on_mode_change:
                    self.on_mode_change(new_mode)
            return True
        
        # Recording toggle
        if key == self.KEY_R:
            self.state.is_recording = not self.state.is_recording
            if self.on_recording_toggle:
                self.on_recording_toggle(self.state.is_recording)
            return True
        
        # Pause toggle
        if key in (self.KEY_P, self.KEY_SPACE):
            self.state.is_paused = not self.state.is_paused
            return True
        
        # Display toggles
        if key == self.KEY_S:
            self.state.show_skeleton = not self.state.show_skeleton
            return True
        
        if key == self.KEY_M:
            self.state.show_metrics = not self.state.show_metrics
            return True
        
        if key == self.KEY_A:
            self.state.show_angles = not self.state.show_angles
            return True
        
        return False
    
    def get_mode_name(self) -> str:
        """Get current mode as display string."""
        return self.state.current_mode.name.lower()
    
    def get_help_text(self) -> str:
        """Get keyboard shortcuts help text."""
        return (
            "Controls: 1-5=Mode | R=Record | P=Pause | "
            "S=Skeleton | M=Metrics | A=Angles | Q=Quit"
        )
