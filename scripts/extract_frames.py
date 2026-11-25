import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True, help="Path to video file")
parser.add_argument("--interval", type=float, default=10, help="Gap in seconds (default: 10)")
args = parser.parse_args()

video_path = Path(args.video)
output_dir = Path("frames") / video_path.stem
output_dir.mkdir(parents=True, exist_ok=True)

try:
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_gap = int(fps * args.interval)
    idx, count = 0, 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if idx % frame_gap == 0:
            cv2.imwrite(str(output_dir / f"frame_{count:04d}.jpg"), frame)
            count += 1
        idx += 1
    cap.release()
except ImportError:
    import av
    container = av.open(str(video_path))
    target_time, count = 0.0, 0
    for frame in container.decode(video=0):
        if frame.time is not None and frame.time >= target_time:
            frame.to_image().save(output_dir / f"frame_{count:04d}.jpg")
            target_time += args.interval
            count += 1

print(f"Saved {count} frames to {output_dir}")
