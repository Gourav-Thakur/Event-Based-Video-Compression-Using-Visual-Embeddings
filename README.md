# Video Frame Extraction

### 1. Setup
Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run
Extract frames at the default 10-second interval:
```bash
python scripts/extract_frames.py --video path/to/video.mp4
```

Extract frames with a custom interval (e.g. 5 seconds):
```bash
python scripts/extract_frames.py --video path/to/video.mp4 --interval 5
```

### Output
Extracted frames are saved in `frames/<video_name>/` (e.g., `frames/my_video/frame_0000.jpg`).
