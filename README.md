# PoseStack

**Unified Human Pose Analysis Demo Platform**

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License">
  <img src="https://img.shields.io/badge/mediapipe-0.10+-orange.svg" alt="MediaPipe">
</p>

A production-quality demonstration system showing how **one unified pose pipeline** serves multiple industries through different interpretation layers.

## ✨ Key Features

- 🎯 **Unified Core Pipeline** — Single pose estimation serving 5 industry modes
- 🏃 **Fitness Mode** — Exercise detection, rep counting, form scoring
- 🏥 **Rehabilitation Mode** — ROM tracking, movement smoothness analysis
- 🔒 **Security Mode** — Fall detection, abnormal posture alerts
- 🎬 **Motion Capture Mode** — Key pose extraction, normalized skeleton export
- 🔧 **Generic Mode** — Raw API access for custom integrations
- 📹 **Export** — Video with overlays + JSON/CSV pose data

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/MindDock/PoseStack.git
cd PoseStack

# Install dependencies
pip install -r requirements.txt

# Run with webcam
python main.py --source webcam

# Run with specific camera
python main.py --source webcam --camera 1

# Run with video file
python main.py --source video --input your_video.mp4
```

## ⌨️ Keyboard Controls

| Key | Action |
|-----|--------|
| `1-5` | Switch industry mode |
| `R` | Toggle recording |
| `S` | Toggle skeleton |
| `M` | Toggle metrics |
| `A` | Toggle angles |
| `P` | Pause |
| `Q` | Quit |

## 📦 Command Line Options

```bash
python main.py [OPTIONS]

Options:
  --source {webcam,video}  Video source type (default: webcam)
  --camera INT             Camera device ID (default: 0)
  --input PATH             Video file path (for video source)
  --output DIR             Output directory (default: output)
  --test                   Run system tests
```

## 🏗️ Architecture

```
┌─────────────┐    ┌─────────────────┐    ┌──────────────┐    ┌─────────────┐
│ Video Input │ → │ Pose Estimator  │ → │ Feature      │ → │ Action Core │
│ (webcam/    │    │ (MediaPipe)     │    │ Engine       │    │ (temporal)  │
│  file)      │    │                 │    │              │    │             │
└─────────────┘    └─────────────────┘    └──────────────┘    └──────┬──────┘
                                                                      │
                            ┌─────────────────────────────────────────┘
                            ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                        Industry Interpretation Layer                       │
├─────────────┬─────────────┬─────────────┬─────────────┬─────────────────┤
│   Fitness   │    Rehab    │  Security   │   MoCap     │     Generic     │
│  (reps,     │  (ROM,      │  (fall,     │  (key       │  (raw API,      │
│   form)     │   smooth)   │   alert)    │   poses)    │   rules)        │
└─────────────┴─────────────┴─────────────┴─────────────┴─────────────────┘
                            │
                            ▼
              ┌──────────────────────────┐
              │    Visualization &       │
              │    Export (video/data)   │
              └──────────────────────────┘
```

**Core Design Principle**: All industries share the same pose estimation and feature extraction — only the interpretation differs.

## 📁 Project Structure

```
PoseStack/
├── main.py                 # Entry point
├── requirements.txt        # Dependencies
│
├── core/                   # Unified perception pipeline
│   ├── video_input.py      # Webcam & file input
│   ├── pose_estimator.py   # MediaPipe wrapper
│   ├── feature_engine.py   # Feature computation
│   └── action_core.py      # Temporal analysis
│
├── interpreters/           # Industry-specific layers
│   ├── fitness.py          # Exercise detection
│   ├── rehabilitation.py   # ROM tracking
│   ├── security.py         # Fall detection
│   ├── mocap.py            # Motion capture
│   └── generic.py          # Raw API
│
├── visualization/          # Display
│   ├── skeleton.py         # Skeleton overlay
│   ├── metrics_display.py  # HUD metrics
│   └── ui.py               # Controls
│
├── export/                 # Output
│   ├── video_exporter.py   # MP4 export
│   └── data_exporter.py    # JSON/CSV export
│
└── utils/                  # Utilities
    ├── math_utils.py       # Geometry
    └── smoothing.py        # Temporal filters
```

## 📤 Output Files

When recording (press `R`):

| File | Description |
|------|-------------|
| `posestack_[timestamp].mp4` | Video with skeleton overlay |
| `posestack_[timestamp].json` | Full pose and feature data |
| `posestack_[timestamp].csv` | Tabular metrics |

## 🧪 Testing

```bash
python main.py --test
```

## 📋 Requirements

- Python 3.9+
- OpenCV
- MediaPipe 0.10+
- NumPy
- SciPy

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

<p align="center">
  Made with ❤️ by <a href="https://github.com/MindDock">MindDock</a>
</p>
