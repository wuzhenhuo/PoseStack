#!/usr/bin/env python3
"""
PoseStack - Unified Human Pose Analysis Demo Platform

A production-quality demonstration system showing how one unified pose pipeline
can serve multiple industries through different interpretation layers.

Usage:
    python main.py --source webcam
    python main.py --source video --input path/to/video.mp4

Controls:
    1-5: Switch industry mode (Fitness, Rehab, Security, MoCap, Generic)
    R: Toggle recording
    S: Screenshot
    P: Pause
    Q: Quit
"""

import argparse
import cv2
import time
import sys
import os
from typing import Dict, Optional

# Core pipeline imports
from core.video_input import VideoInput, InputSource, create_video_input
from core.pose_estimator import PoseEstimator
from core.feature_engine import FeatureEngine
from core.action_core import ActionCore

# Industry interpreters
from interpreters.base import BaseInterpreter
from interpreters.fitness import FitnessInterpreter
from interpreters.rehabilitation import RehabilitationInterpreter
from interpreters.security import SecurityInterpreter
from interpreters.mocap import MocapInterpreter
from interpreters.generic import GenericInterpreter

# Visualization
from visualization.skeleton import SkeletonRenderer, SkeletonStyle
from visualization.metrics_display import MetricsDisplay
from visualization.ui import UIController, IndustryMode

# Export
from export.video_exporter import VideoExporter
from export.data_exporter import DataExporter


class PoseStackDemo:
    """
    Main demo application orchestrating the entire pipeline.
    
    Architecture:
    
    Video Input → Pose Estimator → Feature Engine → Action Core
                                                         ↓
    Display ← Visualization ← Industry Interpreter ← [Fitness|Rehab|Security|...]
       ↓
    Export (Video/JSON/CSV)
    
    Key Design Principle:
    One unified perception pipeline serving multiple industry interpretations.
    All industries share the same pose estimation and feature extraction.
    """
    
    def __init__(
        self,
        source_type: str = "webcam",
        video_path: Optional[str] = None,
        output_dir: str = "output",
        camera_id: int = 0
    ):
        """
        Initialize PoseStack demo.
        
        Args:
            source_type: "webcam" or "video"
            video_path: Path to video file (for video source)
            output_dir: Directory for exports
            camera_id: Camera device ID (default 0)
        """
        self.source_type = source_type
        self.video_path = video_path
        self.output_dir = output_dir
        self.camera_id = camera_id
        
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize core pipeline components
        self.video_input: Optional[VideoInput] = None
        self.pose_estimator = PoseEstimator(
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.feature_engine = FeatureEngine(history_size=30)
        self.action_core = ActionCore(window_size=30)
        
        # Initialize industry interpreters
        self.interpreters: Dict[IndustryMode, BaseInterpreter] = {
            IndustryMode.FITNESS: FitnessInterpreter(),
            IndustryMode.REHABILITATION: RehabilitationInterpreter(),
            IndustryMode.SECURITY: SecurityInterpreter(),
            IndustryMode.MOCAP: MocapInterpreter(),
            IndustryMode.GENERIC: GenericInterpreter()
        }
        self.current_interpreter: BaseInterpreter = self.interpreters[IndustryMode.FITNESS]
        
        # Initialize visualization
        self.skeleton_renderer = SkeletonRenderer()
        self.metrics_display = MetricsDisplay()
        self.ui_controller = UIController()
        
        # Initialize export
        self.video_exporter = VideoExporter(output_dir)
        self.data_exporter = DataExporter(output_dir)
        
        # Set up UI callbacks
        self.ui_controller.on_mode_change = self._on_mode_change
        self.ui_controller.on_recording_toggle = self._on_recording_toggle
        
        # Performance tracking
        self.frame_times = []
        self.fps = 0.0
        self.latency_ms = 0.0
        
        # Window name
        self.window_name = "PoseStack Demo"
    
    def _on_mode_change(self, mode: IndustryMode):
        """Handle industry mode change."""
        self.current_interpreter = self.interpreters[mode]
        self.current_interpreter.activate()
        
        # Update skeleton colors based on mode
        style_map = {
            IndustryMode.FITNESS: SkeletonStyle.fitness(),
            IndustryMode.REHABILITATION: SkeletonStyle.rehabilitation(),
            IndustryMode.SECURITY: SkeletonStyle.security(),
            IndustryMode.MOCAP: SkeletonStyle.mocap(),
            IndustryMode.GENERIC: SkeletonStyle.generic()
        }
        self.skeleton_renderer.set_color_scheme(style_map.get(mode, {}))
        
        print(f"[PoseStack] Switched to {mode.name} mode")
    
    def _on_recording_toggle(self, is_recording: bool):
        """Handle recording toggle."""
        if is_recording:
            if self.video_input:
                width = self.video_input.actual_width
                height = self.video_input.actual_height
                path = self.video_exporter.start(width, height)
                print(f"[PoseStack] Recording started: {path}")
                
                # Start data export session
                self.data_exporter.start_session({
                    'mode': self.ui_controller.get_mode_name(),
                    'source': self.source_type
                })
        else:
            frames = self.video_exporter.stop()
            print(f"[PoseStack] Recording stopped: {frames} frames")
            
            # Export data
            json_path = self.data_exporter.export_json()
            csv_path = self.data_exporter.export_csv()
            print(f"[PoseStack] Data exported: {json_path}, {csv_path}")
    
    def _update_fps(self, frame_time: float):
        """Update FPS calculation."""
        self.frame_times.append(frame_time)
        if len(self.frame_times) > 30:
            self.frame_times.pop(0)
        
        if len(self.frame_times) >= 2:
            avg_time = sum(self.frame_times) / len(self.frame_times)
            self.fps = 1.0 / avg_time if avg_time > 0 else 0
    
    def run(self):
        """
        Run the main demo loop.
        
        This is the core processing pipeline:
        1. Read frame from video input
        2. Estimate pose using MediaPipe
        3. Extract features using Feature Engine
        4. Detect actions using Action Core
        5. Interpret using current industry interpreter
        6. Visualize results
        7. Export if recording
        """
        print("[PoseStack] Initializing...")
        print(f"[PoseStack] Source: {self.source_type}")
        if self.video_path:
            print(f"[PoseStack] Video: {self.video_path}")
        
        # Create video input
        self.video_input = create_video_input(
            self.source_type,
            video_path=self.video_path,
            camera_id=self.camera_id,
            width=1280,
            height=720,
            target_fps=30.0
        )
        
        # Open video source
        if not self.video_input.open():
            print("[PoseStack] ERROR: Failed to open video source")
            return
        
        print(f"[PoseStack] Resolution: {self.video_input.actual_width}x{self.video_input.actual_height}")
        print(f"[PoseStack] FPS: {self.video_input.actual_fps}")
        print("[PoseStack] Press 1-5 to switch modes, Q to quit")
        print("[PoseStack] Controls: " + self.ui_controller.get_help_text())
        
        # Initialize current mode
        self._on_mode_change(self.ui_controller.state.current_mode)
        
        # Create display window
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1280, 720)
        
        try:
            # Main processing loop
            for frame_data in self.video_input.stream():
                loop_start = time.time()
                
                # Handle pause
                if self.ui_controller.state.is_paused:
                    key = cv2.waitKey(100) & 0xFF
                    self.ui_controller.handle_key(key)
                    if self.ui_controller.should_quit:
                        break
                    continue
                
                frame = frame_data.frame
                timestamp = frame_data.timestamp
                
                # Step 1: Pose Estimation
                pose_start = time.time()
                pose_result = self.pose_estimator.process(frame, timestamp)
                pose_time = (time.time() - pose_start) * 1000
                
                # Step 2: Feature Extraction
                features = self.feature_engine.process(pose_result)
                
                # Step 3: Action Detection
                action_state = self.action_core.process(features)
                
                # Step 4: Industry Interpretation
                result = self.current_interpreter.process(features, action_state)
                
                # Step 5: Visualization
                display_frame = frame.copy()
                
                # Draw skeleton if enabled
                if self.ui_controller.state.show_skeleton:
                    if self.ui_controller.state.show_angles:
                        self.skeleton_renderer.render_with_angles(
                            display_frame,
                            pose_result,
                            features.angles.to_dict()
                        )
                    else:
                        self.skeleton_renderer.render(display_frame, pose_result)
                
                # Draw metrics if enabled
                if self.ui_controller.state.show_metrics:
                    self.metrics_display.update(
                        industry=result.industry,
                        status=result.status,
                        metrics=result.metrics,
                        alerts=result.alerts,
                        fps=self.fps,
                        latency_ms=self.latency_ms
                    )
                    self.metrics_display.render(display_frame)
                
                # Draw recording indicator
                if self.ui_controller.state.is_recording:
                    cv2.circle(display_frame, (30, 70), 10, (0, 0, 255), -1)
                    cv2.putText(
                        display_frame, "REC",
                        (50, 75),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )
                
                # Step 6: Export if recording
                if self.ui_controller.state.is_recording:
                    self.video_exporter.write_frame(display_frame)
                    self.data_exporter.add_frame_data(
                        frame_data.frame_number,
                        timestamp,
                        features.to_dict(),
                        result.to_dict()
                    )
                
                # Display frame
                cv2.imshow(self.window_name, display_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                self.ui_controller.handle_key(key)
                
                if self.ui_controller.should_quit:
                    break
                
                # Update performance metrics
                frame_time = time.time() - loop_start
                self.latency_ms = pose_time
                self._update_fps(frame_time)
        
        except KeyboardInterrupt:
            print("\n[PoseStack] Interrupted by user")
        
        finally:
            self._cleanup()
    
    def _cleanup(self):
        """Clean up resources."""
        print("[PoseStack] Shutting down...")
        
        # Stop recording if active
        if self.video_exporter.is_recording():
            self.video_exporter.stop()
            self.data_exporter.export_json()
            self.data_exporter.export_csv()
        
        # Close video input
        if self.video_input:
            self.video_input.close()
        
        # Close windows
        cv2.destroyAllWindows()
        
        print("[PoseStack] Done")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="PoseStack - Unified Human Pose Analysis Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --source webcam
  python main.py --source webcam --camera 1
  python main.py --source video --input sample.mp4

Controls:
  1-5   Switch industry mode
  R     Toggle recording
  S     Screenshot
  P     Pause
  Q     Quit
        """
    )
    
    parser.add_argument(
        "--source",
        type=str,
        choices=["webcam", "video"],
        default="webcam",
        help="Video source type (default: webcam)"
    )
    
    parser.add_argument(
        "--input",
        type=str,
        help="Path to input video file (required for video source)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="output",
        help="Output directory for recordings (default: output)"
    )
    
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device ID (default: 0)"
    )
    
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run system test"
    )
    
    return parser.parse_args()


def run_test():
    """Run system test to verify all components."""
    print("=" * 60)
    print("PoseStack System Test")
    print("=" * 60)
    
    import numpy as np
    
    tests_passed = 0
    tests_failed = 0
    
    def test(name: str, func):
        nonlocal tests_passed, tests_failed
        try:
            func()
            print(f"  ✓ {name}")
            tests_passed += 1
        except Exception as e:
            print(f"  ✗ {name}: {e}")
            tests_failed += 1
    
    print("\n[Core Modules]")
    test("PoseEstimator import", lambda: PoseEstimator())
    test("FeatureEngine import", lambda: FeatureEngine())
    test("ActionCore import", lambda: ActionCore())
    
    print("\n[Industry Interpreters]")
    test("FitnessInterpreter", lambda: FitnessInterpreter())
    test("RehabilitationInterpreter", lambda: RehabilitationInterpreter())
    test("SecurityInterpreter", lambda: SecurityInterpreter())
    test("MocapInterpreter", lambda: MocapInterpreter())
    test("GenericInterpreter", lambda: GenericInterpreter())
    
    print("\n[Visualization]")
    test("SkeletonRenderer", lambda: SkeletonRenderer())
    test("MetricsDisplay", lambda: MetricsDisplay())
    test("UIController", lambda: UIController())
    
    print("\n[Export]")
    test("VideoExporter", lambda: VideoExporter())
    test("DataExporter", lambda: DataExporter())
    
    print("\n[Integration Test]")
    
    def integration_test():
        # Create a dummy frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Initialize pipeline
        estimator = PoseEstimator()
        engine = FeatureEngine()
        core = ActionCore()
        interpreter = FitnessInterpreter()
        renderer = SkeletonRenderer()
        
        # Process frame
        with estimator:
            pose = estimator.process(frame, 0.0)
            features = engine.process(pose)
            action_state = core.process(features)
            result = interpreter.process(features, action_state)
            renderer.render(frame, pose)
        
        assert result.industry == "fitness"
    
    test("Full pipeline execution", integration_test)
    
    print("\n" + "=" * 60)
    print(f"Results: {tests_passed} passed, {tests_failed} failed")
    print("=" * 60)
    
    return tests_failed == 0


def main():
    """Main entry point."""
    args = parse_args()
    
    if args.test:
        success = run_test()
        sys.exit(0 if success else 1)
    
    if args.source == "video" and not args.input:
        print("ERROR: --input required for video source")
        sys.exit(1)
    
    if args.source == "video" and not os.path.exists(args.input):
        print(f"ERROR: Video file not found: {args.input}")
        sys.exit(1)
    
    # Run demo
    demo = PoseStackDemo(
        source_type=args.source,
        video_path=args.input,
        output_dir=args.output,
        camera_id=args.camera
    )
    demo.run()


if __name__ == "__main__":
    main()
