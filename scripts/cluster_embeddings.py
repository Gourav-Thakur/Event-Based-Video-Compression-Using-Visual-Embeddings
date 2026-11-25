import argparse
import sys
from pathlib import Path
import numpy as np
from sklearn.cluster import DBSCAN


def cluster_reduced(
    reduced_dir: str = "./embeddings/reduced",
    output_dir: str = "./embeddings/clusters",
    eps: float = 0.5,
    min_samples: int = 3,
):
    reduced_path = Path(reduced_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    files = sorted([f for f in reduced_path.glob("*.npy") if not f.name.startswith("all_")])
    if not files:
        print(f"No .npy files found in {reduced_dir}")
        return

    # Group files by (video, model, method) combo
    import re
    pattern = re.compile(r"^(.*?)_(frame_\d+)_(.*)_(umap|tsne)$")
    groups = {}
    for f in files:
        m = pattern.match(f.stem)
        if not m:
            continue
        video, frame, model, method = m.groups()
        key = f"{video}|{model}|{method}"
        groups.setdefault(key, []).append((frame, f))

    for key, entries in groups.items():
        entries.sort(key=lambda e: int(re.search(r"\d+", e[0]).group()))
        names = [e[0] for e in entries]
        data = np.array([np.load(e[1]) for e in entries], dtype=np.float32)

        db = DBSCAN(eps=eps, min_samples=min_samples)
        labels = db.fit_predict(data)

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int(np.sum(labels == -1))
        print(f"{key}: {n_clusters} clusters, {n_noise} noise points")

        # Save one .npy per frame with its cluster label
        for frame_name, label in zip(names, labels):
            video, model, method = key.split("|")
            out_file = out_path / f"{video}_{frame_name}_{model}_{method}_cluster.npy"
            np.save(out_file, np.array(label, dtype=np.int32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DBSCAN clustering on 2D reduced embeddings.")
    parser.add_argument("--input-dir", type=str, default="./embeddings/reduced")
    parser.add_argument("--output-dir", type=str, default="./embeddings/clusters")
    parser.add_argument("--eps", type=float, default=0.5, help="DBSCAN epsilon (neighbourhood radius)")
    parser.add_argument("--min-samples", type=int, default=3, help="DBSCAN min_samples")
    args = parser.parse_args()

    cluster_reduced(
        reduced_dir=args.input_dir,
        output_dir=args.output_dir,
        eps=args.eps,
        min_samples=args.min_samples,
    )

    # Re-export data.json with cluster labels
    sys.path.append(str(Path(__file__).parent))
    from export_data import export_embeddings_json
    export_embeddings_json(
        reduced_dir=args.input_dir,
        clusters_dir=args.output_dir,
    )
