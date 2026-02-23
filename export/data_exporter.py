"""
Data Exporter

Exports pose data and metrics to JSON/CSV formats.
"""

import json
import csv
import os
from typing import Dict, List, Any, Optional
from datetime import datetime
from dataclasses import asdict


class DataExporter:
    """
    Data exporter for pose and metrics data.
    
    Features:
    - JSON export with full pose data
    - CSV export for tabular analysis
    - Session metadata inclusion
    - Streaming write support
    """
    
    def __init__(self, output_dir: str = "output"):
        """
        Initialize data exporter.
        
        Args:
            output_dir: Directory for output files
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Session data
        self.session_start: Optional[datetime] = None
        self.session_data: List[Dict] = []
        self.metadata: Dict[str, Any] = {}
    
    def start_session(self, metadata: Optional[Dict] = None):
        """
        Start a new export session.
        
        Args:
            metadata: Optional session metadata
        """
        self.session_start = datetime.now()
        self.session_data = []
        self.metadata = metadata or {}
        self.metadata['session_start'] = self.session_start.isoformat()
    
    def add_frame_data(
        self,
        frame_number: int,
        timestamp: float,
        features: Dict[str, Any],
        interpreter_result: Dict[str, Any]
    ):
        """
        Add data for a single frame.
        
        Args:
            frame_number: Frame index
            timestamp: Frame timestamp
            features: Pose features dictionary
            interpreter_result: Industry interpreter result
        """
        frame_data = {
            'frame': frame_number,
            'timestamp': timestamp,
            'features': features,
            'result': interpreter_result
        }
        self.session_data.append(frame_data)
    
    def export_json(
        self,
        filename: Optional[str] = None,
        include_all_frames: bool = True
    ) -> str:
        """
        Export session data to JSON.
        
        Args:
            filename: Optional custom filename
            include_all_frames: Include all frame data (vs summary only)
            
        Returns:
            Output file path
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"posestack_{timestamp}.json"
        
        output_path = os.path.join(self.output_dir, filename)
        
        export_data = {
            'metadata': self.metadata,
            'session_end': datetime.now().isoformat(),
            'total_frames': len(self.session_data)
        }
        
        if include_all_frames:
            export_data['frames'] = self.session_data
        else:
            # Include only summary statistics
            export_data['summary'] = self._generate_summary()
        
        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        return output_path
    
    def export_csv(
        self,
        filename: Optional[str] = None,
        features_only: bool = True
    ) -> str:
        """
        Export session data to CSV.
        
        Args:
            filename: Optional custom filename
            features_only: Export only core features (vs all data)
            
        Returns:
            Output file path
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"posestack_{timestamp}.csv"
        
        output_path = os.path.join(self.output_dir, filename)
        
        if not self.session_data:
            # Create empty file with headers
            with open(output_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['frame', 'timestamp'])
            return output_path
        
        # Flatten first frame to get column headers
        flat_row = self._flatten_frame(self.session_data[0], features_only)
        headers = list(flat_row.keys())
        
        with open(output_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            
            for frame_data in self.session_data:
                flat_row = self._flatten_frame(frame_data, features_only)
                writer.writerow(flat_row)
        
        return output_path
    
    def _flatten_frame(
        self,
        frame_data: Dict,
        features_only: bool
    ) -> Dict[str, Any]:
        """Flatten nested frame data for CSV export."""
        flat = {
            'frame': frame_data['frame'],
            'timestamp': frame_data['timestamp']
        }
        
        # Flatten features
        if 'features' in frame_data:
            features = frame_data['features']
            
            # Angles
            if 'angles' in features:
                for k, v in features['angles'].items():
                    flat[f'angle_{k}'] = v
            
            # Motion
            if 'motion' in features:
                motion = features['motion']
                flat['motion_energy'] = motion.get('total_motion_energy', 0)
                flat['com_speed'] = motion.get('com_speed', 0)
            
            # Stability
            if 'stability' in features:
                stability = features['stability']
                flat['stability'] = stability.get('position_stability', 0)
                flat['smoothness'] = stability.get('smoothness_score', 0)
        
        if not features_only and 'result' in frame_data:
            result = frame_data['result']
            flat['industry'] = result.get('industry', '')
            flat['status'] = result.get('status', '')
            flat['confidence'] = result.get('confidence', 0)
        
        return flat
    
    def _generate_summary(self) -> Dict[str, Any]:
        """Generate session summary statistics."""
        if not self.session_data:
            return {}
        
        # Basic stats
        total_frames = len(self.session_data)
        duration = self.session_data[-1]['timestamp']
        
        return {
            'total_frames': total_frames,
            'duration_seconds': duration,
            'avg_fps': total_frames / duration if duration > 0 else 0
        }
    
    def clear(self):
        """Clear session data."""
        self.session_data = []
        self.metadata = {}
        self.session_start = None
