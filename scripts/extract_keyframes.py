import argparse
import json
import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).parent))
from save_cluster_grids import make_cluster_grid


def select_cluster_keyframe(pts: list[dict]) -> dict:
    """Selects the frame closest to the cluster's 2D centroid."""
    coords = np.array([[p["x"], p["y"]] for p in pts], dtype=np.float32)
    centroid = coords.mean(axis=0)
    dists = np.linalg.norm(coords - centroid, axis=1)
    best_idx = int(np.argmin(dists))
    return pts[best_idx]


def extract_keyframes(
    data_json: str = "data.json",
    output_dir: str = "./keyframe_grids",
    video: str | None = None,
    model: str | None = None,
    method: str | None = None,
    thumb_width: int = 320,
):
    with open(data_json, "r") as fp:
        data = json.load(fp)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    saved_count = 0

    for key, entry in data.items():
        if video and entry["video"] != video:
            continue
        if model and entry["model"] != model:
            continue
        if method and entry["method"] != method:
            continue

        clusters: dict[int, list[dict]] = {}
        for pt in entry["points"]:
            clusters.setdefault(pt["cluster"], []).append(pt)

        keyframes = []
        for cluster_id, pts in sorted(clusters.items()):
            kf = select_cluster_keyframe(pts)
            if Path(kf["image"]).exists():
                keyframes.append(kf)

        if not keyframes:
            continue

        # Sort keyframes chronologically by frame number
        keyframes.sort(key=lambda p: p["frame_num"])

        img_paths = [Path(kf["image"]) for kf in keyframes]
        labels = [f"c{kf['cluster']} | {kf['frame']}" for kf in keyframes]

        grid_img = make_cluster_grid(img_paths, labels, thumb_width=thumb_width)
        out_file = out_root / f"{entry['video']}_{entry['model']}_{entry['method']}_keyframes.jpg"
        grid_img.save(out_file, quality=92)
        saved_count += 1

        print(f"Saved {len(keyframes)} keyframes -> {out_file}")

    print(f"Done. Total keyframe grids saved: {saved_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract centroid-closest keyframe per cluster and save as a grid per video.")
    parser.add_argument("--data-json", type=str, default="data.json", help="Path to exported data.json")
    parser.add_argument("--output-dir", type=str, default="./keyframe_grids", help="Output directory for keyframe grids")
    parser.add_argument("--video", type=str, default=None, help="Optional filter by video name")
    parser.add_argument("--model", type=str, default=None, help="Optional filter by model tag")
    parser.add_argument("--method", type=str, default=None, choices=["umap", "tsne"], help="Optional filter by reduction method")
    parser.add_argument("--thumb-width", type=int, default=320, help="Width of each keyframe thumbnail in the grid")
    args = parser.parse_args()

    extract_keyframes(
        data_json=args.data_json,
        output_dir=args.output_dir,
        video=args.video,
        model=args.model,
        method=args.method,
        thumb_width=args.thumb_width,
    )
