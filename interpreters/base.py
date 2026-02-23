"""
Base Interpreter Interface

Defines the abstract interface that all industry interpreters must implement.
Ensures consistent API across different industry layers.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field

from core.feature_engine import PoseFeatures
from core.action_core import ActionState


@dataclass
class InterpreterResult:
    """
    Base result class for interpreter output.
    
    Each industry interpreter extends this with specific fields.
    """
    # Industry identifier
    industry: str = ""
    
    # Status message for display
    status: str = ""
    
    # Key metrics for this frame
    metrics: Dict[str, Any] = field(default_factory=dict)
    
    # Alerts/warnings to display
    alerts: List[str] = field(default_factory=list)
    
    # Data for visualization overlay
    display_data: Dict[str, Any] = field(default_factory=dict)
    
    # Confidence in the analysis
    confidence: float = 0.0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for export."""
        return {
            'industry': self.industry,
            'status': self.status,
            'metrics': self.metrics,
            'alerts': self.alerts,
            'confidence': self.confidence
        }


class BaseInterpreter(ABC):
    """
    Abstract base class for industry interpretation layers.
    
    Design Philosophy:
    - All interpreters receive the SAME pose features
    - Each interpreter provides industry-specific analysis
    - Consistent interface enables easy mode switching
    
    Implementation Guide:
    1. Override process() to analyze features
    2. Return InterpreterResult with industry-specific metrics
    3. Use get_display_info() for visualization data
    """
    
    def __init__(self, name: str):
        """
        Initialize interpreter.
        
        Args:
            name: Industry/interpreter identifier
        """
        self.name = name
        self._is_active = False
    
    @property
    def is_active(self) -> bool:
        """Check if interpreter is currently active."""
        return self._is_active
    
    def activate(self):
        """Activate this interpreter."""
        self._is_active = True
        self.on_activate()
    
    def deactivate(self):
        """Deactivate this interpreter."""
        self._is_active = False
        self.on_deactivate()
    
    def on_activate(self):
        """Called when interpreter is activated. Override for setup."""
        pass
    
    def on_deactivate(self):
        """Called when interpreter is deactivated. Override for cleanup."""
        pass
    
    @abstractmethod
    def process(
        self,
        features: PoseFeatures,
        action_state: ActionState
    ) -> InterpreterResult:
        """
        Process pose features and produce industry-specific results.
        
        Args:
            features: Computed pose features for current frame
            action_state: Current action/motion state
            
        Returns:
            Industry-specific analysis results
        """
        pass
    
    @abstractmethod
    def get_display_info(self) -> Dict[str, Any]:
        """
        Get information for visualization display.
        
        Returns:
            Dictionary with display configuration and data
        """
        pass
    
    def reset(self):
        """Reset interpreter state. Override for custom reset."""
        pass
    
    def get_export_data(self) -> Dict[str, Any]:
        """
        Get data for export. Override for custom export format.
        
        Returns:
            Dictionary of exportable data
        """
        return {}
