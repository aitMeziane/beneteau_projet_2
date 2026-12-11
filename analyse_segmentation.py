import csv
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

MODEL_ID = "sayeed99/segformer_b3_clothes"
BASE_DIR = Path("top_influenceurs_2024")
IMG_DIR = BASE_DIR / "IMG"
MASK_DIR = BASE_DIR / "Mask"
OUT_DIR = Path("resultats_etape_5")
MAX_SIDE = 768


def natural_index(path: Path) -> int:
    """Extrait l'indice numérique (ex. 10 pour image_10.png) pour trier de 0 à 49."""
    match = re.search(r"(\d+)", path.stem)
    return int(match.group(1)) if match else 0


def resize_rgb(image: Image.Image, max_side: int = MAX_SIDE) -> Image.Image:
    """Convertit en RGB et limite la plus grande dimension pour accélérer le traitement."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    largest = max(w, h)
    if largest > max_side:
        scale = max_side / largest
        rgb = rgb.resize(
            (max(1, int(w * scale)), max(1, int(h * scale))),
            Image.Resampling.LANCZOS,
        )
    return rgb


def build_palette(num_classes: int) -> np.ndarray:
    """Crée une palette RGB cohérente et déterministe pour chaque ID de classe."""
    rng = np.random.default_rng(42)
    palette = rng.integers(30, 245, size=(max(num_classes, 20), 3), dtype=np.uint8)
    palette[0] = np.array([25, 25, 35], dtype=np.uint8)  # Fond discret
    return palette


def compute_mean_iou_and_dice(
    pred_mask: np.ndarray, gt_mask: np.ndarray, num_classes: int
) -> tuple[float, float, dict[int, float]]:
    """Calcule le mIoU et le Dice moyen sur les classes présentes dans pred ou gt."""
    ious: dict[int, float] = {}
    dices: list[float] = []

    present_classes = set(np.unique(pred_mask).tolist()) | set(np.unique(gt_mask).tolist())
    for c in sorted(present_classes):
        pred_c = pred_mask == c
        gt_c = gt_mask == c
        inter = np.logical_and(pred_c, gt_c).sum()
        union = np.logical_or(pred_c, gt_c).sum()
        denom_dice = pred_c.sum() + gt_c.sum()

        if union > 0:
            ious[int(c)] = float(inter / union)
        if denom_dice > 0:
            dices.append(float((2.0 * inter) / denom_dice))

    mean_iou = float(np.mean(list(ious.values()))) if ious else 0.0
    mean_dice = float(np.mean(dices)) if dices else 0.0
    return mean_iou, mean_dice, ious


def save_side_by_side(
    orig_rgb: Image.Image,
    pred_mask: np.ndarray,
    id2label: dict[int, str],
    palette: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    """Enregistre une figure côte à côte : image originale vs masque coloré + légende."""
    h, w = pred_mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    unique_ids = np.unique(pred_mask)

    for cid in unique_ids:
        color_mask[pred_mask == cid] = palette[int(cid) % len(palette)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    axes[0].imshow(np.array(orig_rgb))
    axes[0].set_title("Image originale")
    axes[0].axis("off")

    axes[1].imshow(color_mask)
    axes[1].set_title("Segmentation prédite")
    axes[1].axis("off")

    patches = [
        mpatches.Patch(
            color=palette[int(cid) % len(palette)] / 255.0,
            label=id2label.get(int(cid), str(cid)),
        )
        for cid in unique_ids
    ]
    if patches:
        fig.legend(
            handles=patches,
            loc="lower center",
            ncol=min(len(patches), 5),
            frameon=True,
            fontsize=8,
        )

    fig.suptitle(title, fontsize=12)
    plt.tight_layout(rect=[0, 0.12, 1, 0.95])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN introuvable dans .env")

    if not IMG_DIR.exists() or not MASK_DIR.exists():
        raise FileNotFoundError("Vérifiez les dossiers IMG et Mask dans top_influenceurs_2024.")

    vis_dir = OUT_DIR / "visualisations"
    pred_mask_dir = OUT_DIR / "masques_predits"
    vis_dir.mkdir(parents=True, exist_ok=True)
    pred_mask_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(IMG_DIR.glob("*.png"), key=natural_index)
    if not image_files:
        raise RuntimeError(f"Aucune image trouvée dans {IMG_DIR}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Chargement de {MODEL_ID} sur {device} pour {len(image_files)} images...")

    processor = SegformerImageProcessor.from_pretrained(MODEL_ID, token=hf_token)
    model = AutoModelForSemanticSegmentation.from_pretrained(MODEL_ID, token=hf_token).to(device)
    model.eval()

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    palette = build_palette(len(id2label))

    rows_csv: list[dict] = []
    class_image_counts: dict[str, int] = {}
    all_ious: list[float] = []
    all_dices: list[float] = []

    for img_path in image_files:
        idx = natural_index(img_path)
        mask_path = MASK_DIR / f"mask_{idx}.png"

        try:
            orig_img = resize_rgb(Image.open(img_path))
            inputs = processor(images=orig_img, return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = model(**inputs)

            upsampled = nn.functional.interpolate(
                outputs.logits.cpu(),
                size=orig_img.size[::-1],
                mode="bilinear",
                align_corners=False,
            )
            pred_mask = upsampled.argmax(dim=1)[0].numpy().astype(np.uint8)

            # Sauvegarde du masque brut (ID de classe par pixel)
            Image.fromarray(pred_mask).save(pred_mask_dir / f"pred_{idx}.png")

            # Visualisation côte à côte
            vis_path = vis_dir / f"comparaison_{idx}.png"
            save_side_by_side(
                orig_img,
                pred_mask,
                id2label,
                palette,
                vis_path,
                f"{img_path.name} — SegFormer B3 Clothes",
            )

            detected_ids = [int(x) for x in np.unique(pred_mask)]
            detected_labels = [id2label.get(c, str(c)) for c in detected_ids]
            for lbl in detected_labels:
                class_image_counts[lbl] = class_image_counts.get(lbl, 0) + 1

            mean_iou = ""
            mean_dice = ""
            if mask_path.exists():
                gt_img = Image.open(mask_path).resize(orig_img.size, Image.Resampling.NEAREST)
                gt_arr = np.array(gt_img)
                # Si le masque ground-truth est en RGB, on prend le 1er canal ou on adapte selon votre encodage
                if gt_arr.ndim == 3:
                    gt_arr = gt_arr[:, :, 0]
                iou_val, dice_val, _ = compute_mean_iou_and_dice(pred_mask, gt_arr, len(id2label))
                mean_iou = round(iou_val, 4)
                mean_dice = round(dice_val, 4)
                all_ious.append(iou_val)
                all_dices.append(dice_val)

            rows_csv.append(
                {
                    "index": idx,
                    "image": img_path.name,
                    "nb_classes": len(detected_labels),
                    "classes": " | ".join(detected_labels),
                    "mean_iou": mean_iou,
                    "mean_dice": mean_dice,
                }
            )
            print(f"[{idx+1}/{len(image_files)}] {img_path.name} -> {len(detected_labels)} classes")

        except Exception as exc:
            print(f"[Erreur] {img_path.name} : {exc}")

    csv_path = OUT_DIR / "resultats_segmentation.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["index", "image", "nb_classes", "classes", "mean_iou", "mean_dice"]
        )
        writer.writeheader()
        writer.writerows(rows_csv)

    summary = {
        "nb_images_traitees": len(rows_csv),
        "frequence_classes_nb_images": dict(
            sorted(class_image_counts.items(), key=lambda x: x[1], reverse=True)
        ),
        "moyenne_iou_globale": round(float(np.mean(all_ious)), 4) if all_ious else None,
        "moyenne_dice_globale": round(float(np.mean(all_dices)), 4) if all_dices else None,
    }
    with open(OUT_DIR / "resume_performances.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\nTerminé ! Résultats enregistrés dans :", OUT_DIR.resolve())


if __name__ == "__main__":
    main()