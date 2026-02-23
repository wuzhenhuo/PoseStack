"""
Metrics Display

HUD overlay for displaying real-time metrics and status.
"""

import cv2
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass


@dataclass
class MetricItem:
    """A single metric to display."""
    label: str
    value: str
    color: Optional[Tuple[int, int, int]] = None


class MetricsDisplay:
    """
    HUD display system for real-time metrics.
    
    Features:
    - Industry-specific metrics panels
    - FPS and latency display
    - Event notifications
    - Progress indicators
    
    Design:
    Clean, readable overlay that doesn't obstruct the main video.
    """
    
    # Display settings
    PANEL_PADDING = 10
    PANEL_ALPHA = 0.7
    LINE_HEIGHT = 25
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.6
    
    def __init__(self):
        """Initialize metrics display."""
        self.metrics: Dict[str, str] = {}
        self.alerts: List[str] = []
        self.status: str = ""
        self.industry: str = ""
        
        # Performance tracking
        self.fps: float = 0.0
        self.latency_ms: float = 0.0
        
        # Colors
        self.text_color = (255, 255, 255)
        self.panel_color = (40, 40, 40)
        self.alert_color = (0, 100, 255)
        self.accent_color = (0, 255, 200)
    
    def set_colors(
        self,
        text: Optional[Tuple[int, int, int]] = None,
        panel: Optional[Tuple[int, int, int]] = None,
        alert: Optional[Tuple[int, int, int]] = None,
        accent: Optional[Tuple[int, int, int]] = None
    ):
        """Update display colors."""
        if text:
            self.text_color = text
        if panel:
            self.panel_color = panel
        if alert:
            self.alert_color = alert
        if accent:
            self.accent_color = accent
    
    def update(
        self,
        industry: str,
        status: str,
        metrics: Dict[str, str],
        alerts: List[str],
        fps: float,
        latency_ms: float
    ):
        """Update all display data."""
        self.industry = industry
        self.status = status
        self.metrics = metrics
        self.alerts = alerts
        self.fps = fps
        self.latency_ms = latency_ms
    
    def _draw_panel(
        self,
        frame: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
        alpha: float = 0.7
    ):
        """Draw semi-transparent panel."""
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (x, y),
            (x + width, y + height),
            self.panel_color,
            -1
        )
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # Draw border
        cv2.rectangle(
            frame,
            (x, y),
            (x + width, y + height),
            self.accent_color,
            1
        )
    
    def _draw_text(
        self,
        frame: np.ndarray,
        text: str,
        position: Tuple[int, int],
        color: Optional[Tuple[int, int, int]] = None,
        scale: float = 0.6,
        bold: bool = False
    ):
        """Draw text with optional shadow."""
        if color is None:
            color = self.text_color
        
        thickness = 2 if bold else 1
        
        # Draw shadow
        shadow_pos = (position[0] + 1, position[1] + 1)
        cv2.putText(
            frame,
            text,
            shadow_pos,
            self.FONT,
            scale,
            (0, 0, 0),
            thickness + 1,
            cv2.LINE_AA
        )
        
        # Draw text
        cv2.putText(
            frame,
            text,
            position,
            self.FONT,
            scale,
            color,
            thickness,
            cv2.LINE_AA
        )
    
    def render(self, frame: np.ndarray) -> np.ndarray:
        """
        Render all metrics overlays.
        
        Args:
            frame: BGR image to draw on
            
        Returns:
            Frame with metrics overlay
        """
        frame_height, frame_width = frame.shape[:2]
        
        # Draw performance stats (top-left)
        self._draw_performance_panel(frame, 10, 10)
        
        # Draw industry mode indicator (top-center)
        self._draw_mode_indicator(frame, frame_width)
        
        # Draw metrics panel (right side)
        self._draw_metrics_panel(frame, frame_width, frame_height)
        
        # Draw alerts (bottom)
        self._draw_alerts(frame, frame_width, frame_height)
        
        # Draw status bar (bottom-left)
        self._draw_status_bar(frame, frame_width, frame_height)
        
        return frame
    
    def _draw_performance_panel(self, frame: np.ndarray, x: int, y: int):
        """Draw FPS and latency display."""
        width = 120
        height = 50
        
        self._draw_panel(frame, x, y, width, height, 0.6)
        
        # FPS
        fps_text = f"FPS: {self.fps:.1f}"
        fps_color = (0, 255, 0) if self.fps >= 25 else (0, 200, 255)
        self._draw_text(frame, fps_text, (x + 10, y + 22), fps_color, 0.5)
        
        # Latency
        latency_text = f"Lat: {self.latency_ms:.1f}ms"
        self._draw_text(frame, latency_text, (x + 10, y + 42), None, 0.5)
    
    def _draw_mode_indicator(self, frame: np.ndarray, frame_width: int):
        """Draw current industry mode indicator."""
        if not self.industry:
            return
        
        text = f"[ {self.industry.upper()} ]"
        (text_width, text_height), _ = cv2.getTextSize(
            text, self.FONT, 0.8, 2
        )
        
        x = (frame_width - text_width) // 2
        y = 30
        
        # Draw background
        padding = 10
        self._draw_panel(
            frame,
            x - padding,
            y - text_height - padding // 2,
            text_width + padding * 2,
            text_height + padding,
            0.7
        )
        
        self._draw_text(frame, text, (x, y), self.accent_color, 0.8, bold=True)
    
    def _draw_metrics_panel(
        self,
        frame: np.ndarray,
        frame_width: int,
        frame_height: int
    ):
        """Draw metrics panel on right side."""
        if not self.metrics:
            return
        
        panel_width = 200
        panel_height = len(self.metrics) * self.LINE_HEIGHT + self.PANEL_PADDING * 2
        panel_x = frame_width - panel_width - 10
        panel_y = 70
        
        self._draw_panel(frame, panel_x, panel_y, panel_width, panel_height)
        
        y_offset = panel_y + self.PANEL_PADDING + 15
        
        for label, value in self.metrics.items():
            # Label
            self._draw_text(
                frame,
                f"{label}:",
                (panel_x + 10, y_offset),
                (180, 180, 180),
                0.5
            )
            
            # Value
            self._draw_text(
                frame,
                str(value),
                (panel_x + 90, y_offset),
                self.text_color,
                0.5
            )
            
            y_offset += self.LINE_HEIGHT
    
    def _draw_alerts(
        self,
        frame: np.ndarray,
        frame_width: int,
        frame_height: int
    ):
        """Draw alert notifications."""
        if not self.alerts:
            return
        
        y = frame_height - 80
        
        for alert in self.alerts[:3]:  # Max 3 alerts
            (text_width, text_height), _ = cv2.getTextSize(
                alert, self.FONT, 0.6, 1
            )
            
            x = (frame_width - text_width) // 2
            
            # Alert background
            padding = 8
            cv2.rectangle(
                frame,
                (x - padding, y - text_height - padding // 2),
                (x + text_width + padding, y + padding // 2),
                self.alert_color,
                -1
            )
            
            self._draw_text(frame, alert, (x, y), (255, 255, 255), 0.6)
            y -= 35
    
    def _draw_status_bar(
        self,
        frame: np.ndarray,
        frame_width: int,
        frame_height: int
    ):
        """Draw status bar at bottom."""
        if not self.status:
            return
        
        bar_height = 35
        bar_y = frame_height - bar_height
        
        # Draw bar background
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (0, bar_y),
            (frame_width, frame_height),
            self.panel_color,
            -1
        )
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw status text
        self._draw_text(
            frame,
            self.status,
            (15, bar_y + 25),
            self.text_color,
            0.7
        )
    
    def draw_progress_bar(
        self,
        frame: np.ndarray,
        progress: float,
        label: str,
        x: int,
        y: int,
        width: int = 150
    ):
        """
        Draw a progress bar.
        
        Args:
            progress: Progress value 0-1
            label: Label to show
            x, y: Position
            width: Bar width
        """
        height = 20
        
        # Background
        cv2.rectangle(
            frame,
            (x, y),
            (x + width, y + height),
            (60, 60, 60),
            -1
        )
        
        # Progress fill
        fill_width = int(width * min(progress, 1.0))
        if fill_width > 0:
            cv2.rectangle(
                frame,
                (x, y),
                (x + fill_width, y + height),
                self.accent_color,
                -1
            )
        
        # Border
        cv2.rectangle(
            frame,
            (x, y),
            (x + width, y + height),
            (100, 100, 100),
            1
        )
        
        # Label
        text = f"{label}: {progress * 100:.0f}%"
        self._draw_text(frame, text, (x, y - 5), None, 0.45)
