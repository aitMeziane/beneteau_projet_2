import os
from pathlib import Path

from dotenv import load_dotenv
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn as nn
from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

MODEL_ID = "sayeed99/segformer_b3_clothes"
IMAGES_DIR = Path("top_influenceurs_2024") / "IMG"
# Dimension maximale (en pixels) pour accélérer l'inférence sur CPU/GPU
MAX_SIDE = 768


def prepare_image(image_path: Path, max_side: int = MAX_SIDE) -> Image.Image:
    """Charge l'image PNG, la convertit en RGB et réduit sa taille si un côté dépasse max_side."""
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        width, height = rgb_img.size
        largest_side = max(width, height)

        if largest_side > max_side:
            scale = max_side / largest_side
            new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            rgb_img = rgb_img.resize(new_size, Image.Resampling.LANCZOS)

        return rgb_img


def main() -> None:
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")

    if not hf_token:
        raise RuntimeError("Variable HF_TOKEN introuvable dans .env")

    if not IMAGES_DIR.exists():
        raise FileNotFoundError(f"Dossier introuvable : {IMAGES_DIR}")

    # Test sur les 3 premières images (image_0.png, image_1.png, image_10.png selon tri alphabétique)
    image_files = sorted(IMAGES_DIR.glob("*.png"))[:3]
    if not image_files:
        print(f"Aucune image .png trouvée dans {IMAGES_DIR}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Chargement du modèle {MODEL_ID} sur {device}...")

    try:
        processor = SegformerImageProcessor.from_pretrained(MODEL_ID, token=hf_token)
        model = AutoModelForSemanticSegmentation.from_pretrained(MODEL_ID, token=hf_token).to(device)
        model.eval()
    except Exception as exc:
        raise RuntimeError(f"Échec du chargement du modèle {MODEL_ID} : {exc}") from exc

    id2label = model.config.id2label

    for img_path in image_files:
        print(f"\n--- {img_path.name} ---")
        try:
            image = prepare_image(img_path)
            inputs = processor(images=image, return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = model(**inputs)

            # Redimensionnement des logits vers la taille de l'image traitée (hauteur, largeur)
            logits = outputs.logits.cpu()
            upsampled_logits = nn.functional.interpolate(
                logits,
                size=image.size[::-1],
                mode="bilinear",
                align_corners=False,
            )
            pred_seg = upsampled_logits.argmax(dim=1)[0]

            unique_ids = pred_seg.unique().tolist()
            labels_found = [id2label.get(int(idx), str(idx)) for idx in unique_ids]
            print(f"  Classes détectées ({len(labels_found)}) : {', '.join(labels_found)}")

            plt.figure(figsize=(6, 6))
            plt.title(f"Segmentation - {img_path.name}")
            plt.imshow(pred_seg.numpy())
            plt.axis("off")
            plt.show()

        except Exception as exc:
            print(f"  [Erreur] Impossible de traiter {img_path.name} : {exc}")


if __name__ == "__main__":
    main()