import argparse
import json
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def make_cluster_grid(
    image_paths: list[Path],
    frame_labels: list[str],
    thumb_width: int = 320,
    padding: int = 8,
    bg_color=(15, 23, 42),
) -> Image.Image:
    """Combines a list of frame images into a single grid image."""
    thumbs = []
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        w, h = img.size
        thumb_h = max(1, int(h * (thumb_width / w)))
        thumbs.append(img.resize((thumb_width, thumb_h), Image.Resampling.LANCZOS))

    cell_w = thumb_width
    cell_h = max(t.height for t in thumbs)
    n = len(thumbs)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)

    grid_w = cols * cell_w + (cols + 1) * padding
    grid_h = rows * cell_h + (rows + 1) * padding
    grid = Image.new("RGB", (grid_w, grid_h), color=bg_color)
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default()

    for idx, (thumb, label) in enumerate(zip(thumbs, frame_labels)):
        r = idx // cols
        c = idx % cols
        x = padding + c * (cell_w + padding)
        y = padding + r * (cell_h + padding)
        grid.paste(thumb, (x, y))

        # Draw frame label badge in top-left corner of the tile
        bbox = draw.textbbox((0, 0), label, font=font)
        badge_w = (bbox[2] - bbox[0]) + 10
        badge_h = (bbox[3] - bbox[1]) + 8
        draw.rectangle([x, y, x + badge_w, y + badge_h], fill=(0, 0, 0))
        draw.text((x + 5, y + 4), label, fill=(248, 250, 252), font=font)

    return grid


def save_cluster_grids(
    data_json: str = "data.json",
    output_dir: str = "./cluster_grids",
    video: str | None = None,
    model: str | None = None,
    method: str | None = None,
    thumb_width: int = 320,
):
    with open(data_json, "r") as fp:
        data = json.load(fp)

    out_root = Path(output_dir)
    total_grids = 0

    for key, entry in data.items():
        if video and entry["video"] != video:
            continue
        if model and entry["model"] != model:
            continue
        if method and entry["method"] != method:
            continue

        # Group points by cluster ID
        clusters: dict[int, list[dict]] = {}
        for pt in entry["points"]:
            clusters.setdefault(pt["cluster"], []).append(pt)

        combo_dir = out_root / f"{entry['video']}_{entry['model']}_{entry['method']}"
        combo_dir.mkdir(parents=True, exist_ok=True)

        for cluster_id, pts in sorted(clusters.items()):
            pts.sort(key=lambda p: p["frame_num"])
            img_paths = [Path(p["image"]) for p in pts if Path(p["image"]).exists()]
            labels = [p["frame"] for p in pts if Path(p["image"]).exists()]
            if not img_paths:
                continue

            grid_img = make_cluster_grid(img_paths, labels, thumb_width=thumb_width)
            cluster_name = "noise" if cluster_id == -1 else f"cluster_{cluster_id:03d}"
            out_file = combo_dir / f"{cluster_name}.jpg"
            grid_img.save(out_file, quality=92)
            total_grids += 1

        print(f"Saved {len(clusters)} cluster grids to {combo_dir}")

    print(f"Done. Total grid images saved: {total_grids}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save all frames of each cluster into one grid image per cluster.")
    parser.add_argument("--data-json", type=str, default="data.json", help="Path to exported data.json")
    parser.add_argument("--output-dir", type=str, default="./cluster_grids", help="Output directory for cluster grids")
    parser.add_argument("--video", type=str, default=None, help="Optional filter by video name")
    parser.add_argument("--model", type=str, default=None, help="Optional filter by model tag")
    parser.add_argument("--method", type=str, default=None, choices=["umap", "tsne"], help="Optional filter by reduction method")
    parser.add_argument("--thumb-width", type=int, default=320, help="Width of each frame thumbnail in the grid")
    args = parser.parse_args()

    save_cluster_grids(
        data_json=args.data_json,
        output_dir=args.output_dir,
        video=args.video,
        model=args.model,
        method=args.method,
        thumb_width=args.thumb_width,
    )
