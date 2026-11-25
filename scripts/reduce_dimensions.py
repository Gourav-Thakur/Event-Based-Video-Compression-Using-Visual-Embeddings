import argparse
from pathlib import Path
import numpy as np
from sklearn.manifold import TSNE
import umap


def load_raw_embeddings(raw_dir: str):
    """Loads all .npy embeddings from raw directory."""
    raw_path = Path(raw_dir)
    files = sorted(list(raw_path.glob("*.npy")))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {raw_dir}")

    names = [f.stem for f in files]
    embeddings = np.array([np.load(f) for f in files], dtype=np.float32)
    return names, embeddings


def reduce_umap(data: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Reduces dimension using UMAP."""
    n_neighbors = min(15, max(2, len(data) - 1))
    reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, random_state=42)
    return reducer.fit_transform(data)


def reduce_tsne(data: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Reduces dimension using t-SNE."""
    perplexity = min(30.0, max(1.0, (len(data) - 1) / 3))
    reducer = TSNE(n_components=n_components, perplexity=perplexity, random_state=42)
    return reducer.fit_transform(data)


def main():
    parser = argparse.ArgumentParser(description="Dimensionality reduction using UMAP and t-SNE.")
    parser.add_argument("--input-dir", type=str, default="./embeddings/raw", help="Folder containing raw .npy embeddings")
    parser.add_argument("--output-dir", type=str, default="./embeddings/reduced", help="Folder to save reduced embeddings")
    parser.add_argument("--method", type=str, default="umap", choices=["umap", "tsne", "both"], help="Reduction method")
    parser.add_argument("--dim", type=int, default=2, help="Target dimensions (e.g., 2 or 3)")
    args = parser.parse_args()

    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    names, data = load_raw_embeddings(args.input_dir)
    print(f"Loaded {len(data)} embeddings of shape {data.shape[1]}")

    methods = ["umap", "tsne"] if args.method == "both" else [args.method]

    for m in methods:
        print(f"Running {m.upper()}...")
        if m == "umap":
            reduced = reduce_umap(data, n_components=args.dim)
        else:
            reduced = reduce_tsne(data, n_components=args.dim)

        for name, emb in zip(names, reduced):
            out_file = out_path / f"{name}_{m}.npy"
            np.save(out_file, emb)

        # Also save the complete array together
        all_file = out_path / f"all_{m}_{args.dim}d.npy"
        np.save(all_file, reduced)
        print(f"Saved individual files and full matrix: {all_file}")

    # Export data.json for the visualization dashboard
    try:
        import sys
        sys.path.append(str(Path(__file__).parent))
        from export_data import export_embeddings_json
        export_embeddings_json(reduced_dir=str(out_path), output_json="data.json")
    except Exception as e:
        print(f"Warning: Could not auto-export data.json: {e}")


if __name__ == "__main__":
    main()
