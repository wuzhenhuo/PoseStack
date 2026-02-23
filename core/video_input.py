"""
Video Input Module

Provides unified interface for webcam and video file input.
Handles frame rate control and stable frame delivery.
"""

import cv2
import time
from typing import Optional, Tuple, Generator
from enum import Enum
from dataclasses import dataclass


class InputSource(Enum):
    """Type of video input source."""
    WEBCAM = "webcam"
    VIDEO_FILE = "video_file"


@dataclass
class FrameData:
    """
    Container for frame data with metadata.
    
    Attributes:
        frame: BGR image as numpy array
        timestamp: Frame timestamp in seconds
        frame_number: Sequential frame index
        source: Input source type
    """
    frame: any  # np.ndarray, using any to avoid import
    timestamp: float
    frame_number: int
    source: InputSource


class VideoInput:
    """
    Unified video input handler for webcam and file sources.
    
    Design Philosophy:
    - Single interface for all video sources
    - Consistent frame rate handling for real-time processing
    - Clean resource management
    
    Usage:
        with VideoInput(source=InputSource.WEBCAM) as video:
            for frame_data in video.stream():
                process(frame_data.frame)
    """
    
    def __init__(
        self,
        source: InputSource = InputSource.WEBCAM,
        video_path: Optional[str] = None,
        camera_id: int = 0,
        width: int = 1280,
        height: int = 720,
        target_fps: float = 30.0
    ):
        """
        Initialize video input.
        
        Args:
            source: Type of input (webcam or video file)
            video_path: Path to video file (required if source is VIDEO_FILE)
            camera_id: Camera device ID for webcam input
            width: Desired frame width for webcam
            height: Desired frame height for webcam
            target_fps: Target frames per second for processing
        """
        self.source = source
        self.video_path = video_path
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.target_fps = target_fps
        
        self.cap: Optional[cv2.VideoCapture] = None
        self.frame_number: int = 0
        self.start_time: float = 0.0
        
        # Actual video properties (set after opening)
        self.actual_fps: float = target_fps
        self.actual_width: int = width
        self.actual_height: int = height
        self.total_frames: int = 0
    
    def open(self) -> bool:
        """
        Open video source.
        
        Returns:
            True if successfully opened
        """
        if self.source == InputSource.WEBCAM:
            self.cap = cv2.VideoCapture(self.camera_id)
            if self.cap.isOpened():
                # Set desired resolution
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        
        elif self.source == InputSource.VIDEO_FILE:
            if self.video_path is None:
                raise ValueError("video_path required for VIDEO_FILE source")
            self.cap = cv2.VideoCapture(self.video_path)
        
        if self.cap is None or not self.cap.isOpened():
            return False
        
        # Get actual properties
        self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.actual_fps = self.cap.get(cv2.CAP_PROP_FPS) or self.target_fps
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        self.frame_number = 0
        self.start_time = time.time()
        
        return True
    
    def close(self):
        """Release video source."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
    
    def read_frame(self) -> Optional[FrameData]:
        """
        Read single frame from source.
        
        Returns:
            FrameData if successful, None if end of stream
        """
        if self.cap is None or not self.cap.isOpened():
            return None
        
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return None
        
        timestamp = time.time() - self.start_time
        frame_data = FrameData(
            frame=frame,
            timestamp=timestamp,
            frame_number=self.frame_number,
            source=self.source
        )
        
        self.frame_number += 1
        return frame_data
    
    def stream(self) -> Generator[FrameData, None, None]:
        """
        Generator that yields frames with timing control.
        
        For video files, maintains consistent playback speed.
        For webcam, yields frames as fast as they're available.
        
        Yields:
            FrameData for each frame
        """
        frame_interval = 1.0 / self.target_fps
        next_frame_time = time.time()
        
        while True:
            frame_data = self.read_frame()
            if frame_data is None:
                break
            
            yield frame_data
            
            # Frame rate control for video files
            if self.source == InputSource.VIDEO_FILE:
                next_frame_time += frame_interval
                sleep_time = next_frame_time - time.time()
                if sleep_time > 0:
                    time.sleep(sleep_time)
    
    def get_progress(self) -> Tuple[int, int]:
        """
        Get playback progress.
        
        Returns:
            Tuple of (current_frame, total_frames)
        """
        return self.frame_number, self.total_frames
    
    def seek(self, frame_number: int) -> bool:
        """
        Seek to specific frame (video file only).
        
        Args:
            frame_number: Target frame number
            
        Returns:
            True if successful
        """
        if self.source != InputSource.VIDEO_FILE or self.cap is None:
            return False
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        self.frame_number = frame_number
        return True
    
    def __enter__(self):
        """Context manager entry."""
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False


def create_video_input(
    source_type: str,
    video_path: Optional[str] = None,
    **kwargs
) -> VideoInput:
    """
    Factory function to create VideoInput from string source type.
    
    Args:
        source_type: "webcam" or "video"
        video_path: Path to video file (for video source)
        **kwargs: Additional arguments passed to VideoInput
        
    Returns:
        Configured VideoInput instance
    """
    if source_type.lower() == "webcam":
        return VideoInput(source=InputSource.WEBCAM, **kwargs)
    elif source_type.lower() in ("video", "file"):
        return VideoInput(
            source=InputSource.VIDEO_FILE,
            video_path=video_path,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown source type: {source_type}")
