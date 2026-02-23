"""
Pose Estimator Module

Wraps MediaPipe Pose for consistent landmark extraction.
Provides normalized interface for downstream pose analysis.

Supports both legacy MediaPipe (solutions API) and newer versions (tasks API).
"""

import numpy as np
from typing import Optional, Dict, List
from dataclasses import dataclass, field
from enum import IntEnum

# Try importing MediaPipe with fallback for different versions
try:
    import mediapipe as mp
    if hasattr(mp, 'solutions'):
        # Legacy MediaPipe API (< 0.10.8)
        MEDIAPIPE_API = "solutions"
    else:
        # New MediaPipe tasks API (>= 0.10.8)
        MEDIAPIPE_API = "tasks"
except ImportError:
    mp = None
    MEDIAPIPE_API = None


class LandmarkIndex(IntEnum):
    """
    MediaPipe Pose landmark indices.
    
    Provides named access to the 33 body landmarks for readable code.
    """
    # Face landmarks
    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    
    # Upper body
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    
    # Lower body
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32


# Skeleton connection pairs for visualization
POSE_CONNECTIONS = [
    # Torso
    (LandmarkIndex.LEFT_SHOULDER, LandmarkIndex.RIGHT_SHOULDER),
    (LandmarkIndex.LEFT_SHOULDER, LandmarkIndex.LEFT_HIP),
    (LandmarkIndex.RIGHT_SHOULDER, LandmarkIndex.RIGHT_HIP),
    (LandmarkIndex.LEFT_HIP, LandmarkIndex.RIGHT_HIP),
    
    # Left arm
    (LandmarkIndex.LEFT_SHOULDER, LandmarkIndex.LEFT_ELBOW),
    (LandmarkIndex.LEFT_ELBOW, LandmarkIndex.LEFT_WRIST),
    
    # Right arm
    (LandmarkIndex.RIGHT_SHOULDER, LandmarkIndex.RIGHT_ELBOW),
    (LandmarkIndex.RIGHT_ELBOW, LandmarkIndex.RIGHT_WRIST),
    
    # Left leg
    (LandmarkIndex.LEFT_HIP, LandmarkIndex.LEFT_KNEE),
    (LandmarkIndex.LEFT_KNEE, LandmarkIndex.LEFT_ANKLE),
    
    # Right leg
    (LandmarkIndex.RIGHT_HIP, LandmarkIndex.RIGHT_KNEE),
    (LandmarkIndex.RIGHT_KNEE, LandmarkIndex.RIGHT_ANKLE),
]


@dataclass
class Landmark:
    """
    Single pose landmark with 3D coordinates and visibility.
    
    Attributes:
        x: X coordinate (normalized 0-1 or world units)
        y: Y coordinate
        z: Z coordinate (depth)
        visibility: Confidence score (0-1)
    """
    x: float
    y: float
    z: float
    visibility: float
    
    def to_numpy(self) -> np.ndarray:
        """Convert to numpy array [x, y, z]."""
        return np.array([self.x, self.y, self.z])
    
    def to_2d(self) -> np.ndarray:
        """Convert to 2D numpy array [x, y]."""
        return np.array([self.x, self.y])


@dataclass
class PoseResult:
    """
    Complete pose estimation result.
    
    Design: Provides both normalized coordinates (for visualization)
    and world coordinates (for 3D analysis) with per-landmark confidence.
    
    Attributes:
        landmarks: Dict mapping LandmarkIndex to Landmark (normalized coords)
        world_landmarks: Dict mapping LandmarkIndex to Landmark (world coords)
        timestamp: Frame timestamp
        confidence: Overall pose detection confidence
    """
    landmarks: Dict[LandmarkIndex, Landmark] = field(default_factory=dict)
    world_landmarks: Dict[LandmarkIndex, Landmark] = field(default_factory=dict)
    timestamp: float = 0.0
    confidence: float = 0.0
    
    def get_landmark(self, index: LandmarkIndex) -> Optional[Landmark]:
        """Get landmark by index."""
        return self.landmarks.get(index)
    
    def get_world_landmark(self, index: LandmarkIndex) -> Optional[Landmark]:
        """Get world landmark by index."""
        return self.world_landmarks.get(index)
    
    def get_all_numpy(self) -> np.ndarray:
        """
        Get all landmarks as numpy array.
        
        Returns:
            Array of shape (33, 3) with [x, y, z] for each landmark
        """
        result = np.zeros((33, 3))
        for idx in LandmarkIndex:
            if idx in self.landmarks:
                result[idx] = self.landmarks[idx].to_numpy()
        return result
    
    def get_visibility(self) -> np.ndarray:
        """
        Get visibility scores for all landmarks.
        
        Returns:
            Array of shape (33,) with visibility scores
        """
        result = np.zeros(33)
        for idx in LandmarkIndex:
            if idx in self.landmarks:
                result[idx] = self.landmarks[idx].visibility
        return result


class PoseEstimatorLegacy:
    """
    MediaPipe Pose wrapper using the legacy solutions API.
    """
    
    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5
    ):
        self.config = {
            'static_image_mode': static_image_mode,
            'model_complexity': model_complexity,
            'smooth_landmarks': smooth_landmarks,
            'min_detection_confidence': min_detection_confidence,
            'min_tracking_confidence': min_tracking_confidence
        }
        
        self.mp_pose = mp.solutions.pose
        self.pose = None
    
    def _start(self):
        self.pose = self.mp_pose.Pose(**self.config)
    
    def _stop(self):
        if self.pose is not None:
            self.pose.close()
            self.pose = None
    
    def process(self, frame: np.ndarray, timestamp: float = 0.0) -> PoseResult:
        if self.pose is None:
            self._start()
        
        rgb_frame = frame[:, :, ::-1]
        results = self.pose.process(rgb_frame)
        
        pose_result = PoseResult(timestamp=timestamp)
        
        if results.pose_landmarks is not None:
            for idx in LandmarkIndex:
                lm = results.pose_landmarks.landmark[idx]
                pose_result.landmarks[idx] = Landmark(
                    x=lm.x, y=lm.y, z=lm.z, visibility=lm.visibility
                )
            visibilities = [lm.visibility for lm in results.pose_landmarks.landmark]
            pose_result.confidence = np.mean(visibilities)
        
        if results.pose_world_landmarks is not None:
            for idx in LandmarkIndex:
                lm = results.pose_world_landmarks.landmark[idx]
                pose_result.world_landmarks[idx] = Landmark(
                    x=lm.x, y=lm.y, z=lm.z, visibility=lm.visibility
                )
        
        return pose_result
    
    def __enter__(self):
        self._start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self._stop()
        return False


class PoseEstimatorTasks:
    """
    MediaPipe Pose wrapper using the newer tasks API.
    """
    
    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5
    ):
        self.static_image_mode = static_image_mode
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        
        self.landmarker = None
        self._setup_landmarker()
    
    def _setup_landmarker(self):
        """Set up the pose landmarker using tasks API."""
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            import urllib.request
            import os
            
            # Download model if not exists
            model_path = os.path.expanduser("~/.mediapipe/pose_landmarker.task")
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            
            if not os.path.exists(model_path):
                print("[PoseStack] Downloading pose model...")
                model_url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
                urllib.request.urlretrieve(model_url, model_path)
                print("[PoseStack] Model downloaded successfully")
            
            base_options = python.BaseOptions(model_asset_path=model_path)
            
            running_mode = (
                vision.RunningMode.IMAGE if self.static_image_mode
                else vision.RunningMode.VIDEO
            )
            
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=running_mode,
                min_pose_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
                output_segmentation_masks=False
            )
            
            self.landmarker = vision.PoseLandmarker.create_from_options(options)
            self._timestamp_ms = 0
            
        except Exception as e:
            print(f"[PoseStack] Warning: Could not initialize tasks API: {e}")
            self.landmarker = None
    
    def _start(self):
        if self.landmarker is None:
            self._setup_landmarker()
    
    def _stop(self):
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None
    
    def process(self, frame: np.ndarray, timestamp: float = 0.0) -> PoseResult:
        pose_result = PoseResult(timestamp=timestamp)
        
        if self.landmarker is None:
            return pose_result
        
        try:
            from mediapipe import Image, ImageFormat
            
            rgb_frame = frame[:, :, ::-1].copy()
            mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)
            
            self._timestamp_ms = int(timestamp * 1000)
            
            if self.static_image_mode:
                results = self.landmarker.detect(mp_image)
            else:
                results = self.landmarker.detect_for_video(mp_image, self._timestamp_ms)
            
            if results.pose_landmarks and len(results.pose_landmarks) > 0:
                landmarks = results.pose_landmarks[0]
                for idx in LandmarkIndex:
                    if idx < len(landmarks):
                        lm = landmarks[idx]
                        visibility = getattr(lm, 'visibility', 0.9)
                        pose_result.landmarks[idx] = Landmark(
                            x=lm.x, y=lm.y, z=lm.z, visibility=visibility
                        )
                
                visibilities = [
                    getattr(lm, 'visibility', 0.9) for lm in landmarks
                ]
                pose_result.confidence = np.mean(visibilities) if visibilities else 0.0
            
            if results.pose_world_landmarks and len(results.pose_world_landmarks) > 0:
                world_landmarks = results.pose_world_landmarks[0]
                for idx in LandmarkIndex:
                    if idx < len(world_landmarks):
                        lm = world_landmarks[idx]
                        visibility = getattr(lm, 'visibility', 0.9)
                        pose_result.world_landmarks[idx] = Landmark(
                            x=lm.x, y=lm.y, z=lm.z, visibility=visibility
                        )
        
        except Exception as e:
            print(f"[PoseStack] Pose detection error: {e}")
        
        return pose_result
    
    def __enter__(self):
        self._start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self._stop()
        return False


class PoseEstimator:
    """
    MediaPipe Pose wrapper for human pose estimation.
    
    Automatically selects the appropriate API based on MediaPipe version.
    
    Design Philosophy:
    - Clean abstraction over MediaPipe
    - Consistent output format for downstream processing
    - Resource management and efficient processing
    
    Usage:
        estimator = PoseEstimator()
        with estimator:
            result = estimator.process(frame)
            if result.confidence > 0.5:
                angle = compute_angle(result.landmarks)
    """
    
    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5
    ):
        """
        Initialize pose estimator.
        
        Args:
            static_image_mode: Treat each frame independently (vs video tracking)
            model_complexity: 0, 1, or 2 (accuracy vs speed tradeoff)
            smooth_landmarks: Apply temporal smoothing
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
        """
        if MEDIAPIPE_API == "solutions":
            self._impl = PoseEstimatorLegacy(
                static_image_mode=static_image_mode,
                model_complexity=model_complexity,
                smooth_landmarks=smooth_landmarks,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
        elif MEDIAPIPE_API == "tasks":
            self._impl = PoseEstimatorTasks(
                static_image_mode=static_image_mode,
                model_complexity=model_complexity,
                smooth_landmarks=smooth_landmarks,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
        else:
            raise ImportError("MediaPipe is not installed or not compatible")
    
    def _start(self):
        self._impl._start()
    
    def _stop(self):
        self._impl._stop()
    
    def process(self, frame: np.ndarray, timestamp: float = 0.0) -> PoseResult:
        return self._impl.process(frame, timestamp)
    
    def __enter__(self):
        self._impl.__enter__()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        return self._impl.__exit__(exc_type, exc_val, exc_tb)
