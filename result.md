# Video Keyframe Extraction — Results

## Overview
This pipeline extracts keyframes from videos by grouping visually and temporally coherent frames:

1. **Frame Extraction** (`scripts/extract_frames.py`) — Samples video frames at a fixed interval (default 10s).
2. **Vision Embeddings** (`scripts/generate_embeddings.py`) — Generates 768-D embeddings using HuggingFace Vision Transformers (`facebook/dinov2-base`, `openai/clip-vit-base-patch32`, `salesforce/blip-vqa-base`).
3. **Dimensionality Reduction** (`scripts/reduce_dimensions.py`) — Projects embeddings to 2D via **UMAP** and **t-SNE**.
4. **Clustering & Temporal Unwrapping** (`scripts/cluster_embeddings.py`) — Clusters 2D vectors with **DBSCAN** and runs `temporal_unwrap` so each contiguous temporal segment gets a unique cluster ID.
5. **Keyframe Selection** (`scripts/extract_keyframes.py`) — Picks the frame closest to each cluster's 2D centroid as its keyframe.

---

## Results

### 1. 2D Embedding Visualization
Interactive 2D scatter plot (`kitchen` video, `facebook_dinov2-base`, `t-SNE`, `eps=1.5`, `min_samples=2`). Points are coloured by temporally unwrapped cluster, connected chronologically with dotted lines, and clickable to inspect the corresponding frame (`frame_0049` shown on the right).

![2D Embedding Visualization](result%20images/Vis_2d.png)

---

### 2. 3D Embedding Visualization (with Frame # as Z-Axis)
Adding **Frame #** as the 3rd dimension separates recurring or visually similar scenes along the timeline, making scene transitions and cluster duration easy to see.

![3D Embedding Visualization](result%20images/Vis_3d.png)

---

### 3. Example Cluster Grid
Frames grouped into a single cluster (`frame_0046`–`frame_0050` from the `wild` video) showing consistent visual content within the segment.

![Example Cluster Grid](result%20images/Example_cluster.jpg)

---

### 4. Extracted Video Keyframes
One centroid-closest keyframe per cluster (`c0` through `c31`), summarizing the entire `wild` video into a compact visual storyboard.

![Video Keyframes Grid](result%20images/Video_keyframes.jpg)
