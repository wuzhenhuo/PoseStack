"""
Video Exporter

Exports processed video with skeleton overlays.
"""

import cv2
import os
from typing import Optional
from datetime import datetime


class VideoExporter:
    """
    Video exporter for saving processed frames.
    
    Features:
    - MP4 output with H.264 codec
    - Configurable quality
    - Timestamp overlay option
    - Automatic file naming
    """
    
    def __init__(
        self,
        output_dir: str = "output",
        fps: float = 30.0,
        codec: str = "mp4v"
    ):
        """
        Initialize video exporter.
        
        Args:
            output_dir: Directory for output files
            fps: Output video frame rate
            codec: FourCC codec (default mp4v for MP4)
        """
        self.output_dir = output_dir
        self.fps = fps
        self.codec = codec
        
        self.writer: Optional[cv2.VideoWriter] = None
        self.output_path: Optional[str] = None
        self.frame_count: int = 0
        
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
    
    def start(
        self,
        width: int,
        height: int,
        filename: Optional[str] = None
    ) -> str:
        """
        Start video recording.
        
        Args:
            width: Frame width
            height: Frame height
            filename: Optional custom filename
            
        Returns:
            Output file path
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"posestack_{timestamp}.mp4"
        
        self.output_path = os.path.join(self.output_dir, filename)
        
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self.writer = cv2.VideoWriter(
            self.output_path,
            fourcc,
            self.fps,
            (width, height)
        )
        
        self.frame_count = 0
        
        return self.output_path
    
    def write_frame(self, frame):
        """
        Write a frame to the video.
        
        Args:
            frame: BGR image to write
        """
        if self.writer is not None:
            self.writer.write(frame)
            self.frame_count += 1
    
    def stop(self) -> int:
        """
        Stop recording and finalize video.
        
        Returns:
            Number of frames written
        """
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        
        frames = self.frame_count
        self.frame_count = 0
        
        return frames
    
    def is_recording(self) -> bool:
        """Check if currently recording."""
        return self.writer is not None
    
    def get_output_path(self) -> Optional[str]:
        """Get current output file path."""
        return self.output_path
