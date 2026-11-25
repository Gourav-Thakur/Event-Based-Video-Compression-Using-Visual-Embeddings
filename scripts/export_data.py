import json
import re
from pathlib import Path
import numpy as np


def export_embeddings_json(
    reduced_dir: str = "embeddings/reduced",
    clusters_dir: str = "embeddings/clusters",
    frames_dir: str = "frames",
    output_json: str = "data.json",
):
    reduced_path = Path(reduced_dir)
    clusters_path = Path(clusters_dir)
    frames_path = Path(frames_dir)

    files = sorted([f for f in reduced_path.glob("*.npy") if not f.name.startswith("all_")])
    data = {}
    pattern = re.compile(r"^(.*?)_(frame_\d+)_(.*)_(umap|tsne)$")

    for f in files:
        stem = f.stem
        match = pattern.match(stem)
        if not match:
            continue
        video, frame, model, method = match.groups()

        vec = np.load(f).tolist()

        img_rel_path = f"{frames_dir}/{video}/{frame}.jpg"
        if not (frames_path / video / f"{frame}.jpg").exists():
            matched_imgs = list((frames_path / video).glob(f"{frame}.*"))
            if matched_imgs:
                img_rel_path = f"{frames_dir}/{video}/{matched_imgs[0].name}"

        # Load cluster label if available
        cluster_file = clusters_path / f"{video}_{frame}_{model}_{method}_cluster.npy"
        cluster = int(np.load(cluster_file)) if cluster_file.exists() else -1

        key = f"{video}|{model}|{method}"
        if key not in data:
            data[key] = {
                "video": video,
                "model": model,
                "method": method,
                "points": [],
            }

        frame_num = int(re.search(r"\d+", frame).group())
        data[key]["points"].append({
            "frame": frame,
            "frame_num": frame_num,
            "x": float(vec[0]),
            "y": float(vec[1]),
            "cluster": cluster,
            "image": img_rel_path,
        })

    for key in data:
        data[key]["points"].sort(key=lambda p: p["frame_num"])

    out_file = Path(output_json)
    with open(out_file, "w") as fp:
        json.dump(data, fp, indent=2)

    print(f"Exported {len(data)} combinations into {out_file} ({out_file.stat().st_size} bytes)")


if __name__ == "__main__":
    export_embeddings_json()
