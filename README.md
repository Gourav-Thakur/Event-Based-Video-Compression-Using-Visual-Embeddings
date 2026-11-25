# Project

## Setup
```bash
pip install -r requirements.txt
```

---

## Step 1 — Extract Frames
```bash
# Default 10-second interval
python scripts/extract_frames.py --video path/to/video.mp4

# Custom interval (e.g. 5 seconds)
python scripts/extract_frames.py --video path/to/video.mp4 --interval 5
```
Frames saved to `frames/<video_name>/`.

---

## Step 2 — Generate Embeddings
```bash
# DINOv2-base (default, 768-dim)
python scripts/generate_embeddings.py

# CLIP
python scripts/generate_embeddings.py --model openai/clip-vit-base-patch32

# BLIP
python scripts/generate_embeddings.py --model salesforce/blip-vqa-base
```
Embeddings saved to `embeddings/raw/`.

---

## Step 3 — Dimensionality Reduction
```bash
# UMAP
python scripts/reduce_dimensions.py --method umap

# t-SNE
python scripts/reduce_dimensions.py --method tsne

# Both
python scripts/reduce_dimensions.py --method both
```
Reduced embeddings saved to `embeddings/reduced/`. Also auto-updates `data.json`.

---

## Step 4 — Cluster (DBSCAN)
```bash
python scripts/cluster_embeddings.py --eps 1.5 --min-samples 2
```
Cluster labels saved to `embeddings/clusters/`. Also auto-updates `data.json`.

---

## Step 5 — Visualise
```bash
# Start the dev server (supports live re-clustering from the UI)
python server.py
```
Open **http://localhost:8000** in your browser.

Use the **EPS**, **Min Samples** inputs and the **Re-cluster** button in the top-right of the page to rerun DBSCAN with new parameters without touching the terminal.
