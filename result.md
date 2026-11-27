# Event-Based Video Compression Using Visual Embeddings

## Overview

This project explores an event-based approach to video compression by identifying visually similar frames, grouping them into temporally coherent events, and retaining one representative keyframe per event.

Instead of encoding every frame, the pipeline selects a compact set of keyframes that captures the visual content and evolution of the video. In our experiments on selected YouTube videos, this approach achieved approximately **90% frame reduction**, retaining around **10% of the frames**.

## Methodology

The pipeline consists of five main stages:

1. **Frame Sampling** (`scripts/extract_frames.py`)

   Sample frames from the input video at a fixed frame rate. In this project, we use **0.5 FPS** (one frame every two seconds) to keep the computational cost manageable.

2. **Visual Embedding Extraction** (`scripts/generate_embeddings.py`)

   Extract visual feature embeddings for each sampled frame using three vision models:

   - **DINOv2** — `facebook/dinov2-base`
   - **CLIP** — `openai/clip-vit-base-patch32`
   - **BLIP** — `salesforce/blip-vqa-base`

   These embeddings represent the visual content of the frames and provide the feature space used to identify visual similarities.

3. **Dimensionality Reduction** (`scripts/reduce_dimensions.py`)

   Reduce the high-dimensional visual embeddings to **2 dimensions (2D)** before clustering. This produces a compact representation of each frame while retaining the structure needed to identify visual similarities. The project supports dimensionality-reduction techniques such as **UMAP** and **t-SNE**.

4. **Visual Clustering** (`scripts/cluster_embeddings.py`)

   Apply **DBSCAN to the 2D reduced embeddings** to group visually similar frames into clusters. DBSCAN is density-based, so it can identify groups of similar frames without requiring the number of clusters to be specified in advance.

5. **Temporal Unwrapping**

   Visual similarity alone does not necessarily imply that frames belong to the same event: a similar scene may appear at multiple points in a video. To account for this, we apply a temporal unwrapping algorithm.

   The algorithm introduces time as an additional dimension and separates visually similar frames into temporally coherent clusters. These clusters represent distinct events in the video.

6. **Keyframe Selection** (`scripts/extract_keyframes.py`)

   Select one representative frame from each event. Specifically, we choose the frame nearest to its cluster centroid. This gives us a keyframe that represents the visual content of that event.

   The resulting collection of keyframes acts as a compact visual representation of the original video.

## Results

We evaluated the approach on selected videos from YouTube. The pipeline achieved approximately **90% reduction in the number of frames**, allowing the video to be represented using roughly **10% of the frames**.

Among the combinations of embedding models and dimensionality-reduction techniques we tested, **CLIP embeddings combined with t-SNE performed best overall** for this task.

The following visualizations illustrate the clustering process, temporal structure, and final keyframe selection.

### 1. 2D Visual Embedding and Cluster Visualization

An interactive 2D projection of the frame embeddings from the `kitchen` video, using `facebook/dinov2-base` and t-SNE (`eps=1.5`, `min_samples=2`).

Points are coloured according to their temporally unwrapped cluster. Dotted lines connect frames in chronological order, making it possible to inspect how visual content evolves over time. Individual points can be selected to inspect their corresponding video frames.

![2D Embedding Visualization](result_images/Vis_2d.png)

### 2. 3D Visualization with Time as an Additional Dimension

The 3D visualization adds frame number as the Z-axis. This makes the temporal distribution of visually similar frames easier to inspect and illustrates how temporal unwrapping separates recurring visual content across different parts of the video.

![3D Embedding Visualization](result_images/Vis_3d.png)

### 3. Example of a Temporally Coherent Event

The following example shows frames assigned to a single cluster in the `wild` video (`frame_0046`–`frame_0050`). The frames have consistent visual content and belong to the same temporal segment.

![Example Cluster Grid](result_images/Example_cluster.jpg)

### 4. Final Extracted Keyframes

The final output contains one representative keyframe per event. The example below shows keyframes `c0` through `c31`, providing a compact visual storyboard of the `wild` video.

![Video Keyframes Grid](result_images/Video_keyframes.jpg)

### 5. Keyframe Extraction Comparison

The following grids show the keyframes extracted from the [video on YouTube](https://www.youtube.com/watch?v=Lvdxgyn6CEw). Each embedding model is evaluated with both dimensionality-reduction methods, **t-SNE** and **UMAP**. The images are grouped by model to make the resulting keyframe selections easy to compare.

#### DINOv2 (`facebook/dinov2-base`)

**t-SNE**

![Walking video keyframes — DINOv2 with t-SNE](keyframe_grids/walking_facebook_dinov2-base_tsne_keyframes.jpg)

**UMAP**

![Walking video keyframes — DINOv2 with UMAP](keyframe_grids/walking_facebook_dinov2-base_umap_keyframes.jpg)

#### CLIP (`openai/clip-vit-base-patch32`)

**t-SNE**

![Walking video keyframes — CLIP with t-SNE](keyframe_grids/walking_openai_clip-vit-base-patch32_tsne_keyframes.jpg)

**UMAP**

![Walking video keyframes — CLIP with UMAP](keyframe_grids/walking_openai_clip-vit-base-patch32_umap_keyframes.jpg)

#### BLIP (`salesforce/blip-vqa-base`)

**t-SNE**

![Walking video keyframes — BLIP with t-SNE](keyframe_grids/walking_salesforce_blip-vqa-base_tsne_keyframes.jpg)

**UMAP**

![Walking video keyframes — BLIP with UMAP](keyframe_grids/walking_salesforce_blip-vqa-base_umap_keyframes.jpg)

## Summary

The project demonstrates a practical event-based video compression pipeline:

- Sample the video at a computationally manageable frame rate.
- Represent frames using visual embeddings from DINOv2, CLIP, and BLIP.
- Reduce the visual embeddings to 2D; **BLIP + t-SNE performed best among the tested combinations**.
- Cluster the 2D reduced embeddings using DBSCAN.
- Apply temporal unwrapping to obtain temporally coherent events.
- Select the frame nearest to each event's centroid as its representative keyframe.

By retaining one keyframe per event rather than all sampled frames, the approach achieved approximately **90% frame reduction** on the evaluated YouTube videos.
