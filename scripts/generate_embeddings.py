import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoProcessor


def get_model_and_processor(model_name: str, device: str = "cpu"):
    """Loads processor and model for vision embeddings."""
    name_lower = model_name.lower()
    if "clip" in name_lower or "blip" in name_lower:
        processor = AutoProcessor.from_pretrained(model_name)
    else:
        processor = AutoImageProcessor.from_pretrained(model_name)

    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    return processor, model


def extract_embedding(model, processor, image: Image.Image, model_name: str, device: str = "cpu") -> np.ndarray:
    """Extracts a 768-dim embedding for an image."""
    name_lower = model_name.lower()
    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        if "clip" in name_lower:
            # vision_model pooler_output gives 768 dim (instead of projected 512 dim)
            outputs = model.vision_model(**inputs)
            emb = outputs.pooler_output
        elif "blip" in name_lower:
            # BLIP vision model outputs 768 dim
            outputs = model.vision_model(**inputs)
            emb = outputs[0][:, 0, :]
        else:
            # DINOv2-base outputs 768 dim
            outputs = model(**inputs)
            emb = outputs.last_hidden_state[:, 0, :]

    emb = emb.squeeze(0).cpu().numpy().astype(np.float32)
    assert emb.shape[0] == 768, f"Expected 768 dimensions, got {emb.shape[0]}"
    return emb


def process_frames(frames_dir: str, model_name: str, output_dir: str = "./embeddings/raw", device: str = "cpu"):
    """Reads frames from subfolders and saves 768-dim embeddings as .npy files."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    processor, model = get_model_and_processor(model_name, device=device)
    model_tag = model_name.replace("/", "_")

    frames_root = Path(frames_dir)
    image_files = sorted([p for p in frames_root.rglob("*") if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])

    for img_path in image_files:
        folder_name = img_path.parent.name
        frame_name = img_path.stem
        output_file = out_path / f"{folder_name}_{frame_name}_{model_tag}.npy"

        image = Image.open(img_path).convert("RGB")
        emb = extract_embedding(model, processor, image, model_name, device=device)
        np.save(output_file, emb)
        print(f"Saved: {output_file.name} | shape: {emb.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract 768-dim vision embeddings from frames.")
    parser.add_argument("--frames-dir", type=str, default="./frames", help="Path to frames folder")
    parser.add_argument(
        "--model",
        type=str,
        default="facebook/dinov2-base",
        choices=["facebook/dinov2-base", "openai/clip-vit-base-patch32", "salesforce/blip-vqa-base"],
        help="Vision Transformer model (default: facebook/dinov2-base for 768-dim)",
    )
    parser.add_argument("--output-dir", type=str, default="./embeddings/raw", help="Folder to save .npy files")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    args = parser.parse_args()

    process_frames(
        frames_dir=args.frames_dir,
        model_name=args.model,
        output_dir=args.output_dir,
        device=args.device,
    )
