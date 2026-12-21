"""Package all trained zero-server ML JSON bundles and 4 curated CC0 sample photos for web/."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

ART_DIR = Path("artifacts")
WEB_DIR = Path("web")
MODELS_DIR = WEB_DIR / "models"
SAMPLES_DIR = WEB_DIR / "samples"
CHARTS_DIR = WEB_DIR / "charts"
PAW_CSV = Path("data/pawpularity_clean/train.csv")
PAW_IMG_DIR = Path("data/pawpularity_clean/train")

MODEL_FILES = [
    "adoption_model_browser.json",
    "pawpularity_model_browser.json",
    "fraud_guard_browser.json",
    "adoption_metrics.json",
    "pawpularity_fraud_metrics.json",
    "unit_economics.json",
    "curated_shelter_pets.json",
]

CHART_FILES = [
    "model_a_calibration_importance.png",
    "model_b_diagnostics_importance.png",
    "unit_economics_comparison.png",
]


def save_resized_sample(src_img: Path, dst_img: Path, max_side: int = 640):
    with Image.open(src_img) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
        im.save(dst_img, format="JPEG", quality=88, optimize=True)
        return im.size


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    total_bytes = 0
    for fn in MODEL_FILES:
        src = ART_DIR / fn
        dst = MODELS_DIR / fn
        shutil.copy2(src, dst)
        sz = dst.stat().st_size
        total_bytes += sz
        print(f"Copied {fn:35s} ({sz/1024:.1f} KB)")

    for fn in CHART_FILES:
        src = ART_DIR / "charts" / fn
        if src.exists():
            shutil.copy2(src, CHARTS_DIR / fn)
            print(f"Copied chart {fn}")

    # Load fraud watchlist so sample photos are clean (not accidentally flagged as stolen!)
    with open(ART_DIR / "fraud_guard_browser.json", "r", encoding="utf-8") as f:
        fraud_data = json.load(f)
    watch_ids = {item["id"] for item in fraud_data["watchlist_sample"]}

    df_meta = pd.read_csv(PAW_CSV)
    df_vis = pd.read_csv(ART_DIR / "pawpularity_visual_features.csv")
    df = df_meta.merge(df_vis.drop(columns=["Pawpularity"]), on="Id", how="inner")
    df["not_watch"] = ~df["Id"].str[:10].isin(watch_ids)
    df = df[df["not_watch"]].copy()

    # Pick 4 distinct real CC0 photos showcasing all live ML diagnostics:
    # 1) High-appeal sharp bright close-up portrait
    c1 = df[
        (df["Near"] == 1)
        & (df["Eyes"] == 1)
        & (df["Blur"] == 0)
        & (df["Collage"] == 0)
        & (df["Info"] == 0)
        & (df["Pawpularity"] >= 80)
        & (df["luma_mean"].between(0.45, 0.72))
        & (df["laplacian_center"] > df["laplacian_center"].quantile(0.75))
        & (df["aspect_ratio"].between(0.75, 1.35))
    ].sort_values("laplacian_center", ascending=False).iloc[0]

    # 2) Dark / underexposed coat pet (great demo for 1-Click Auto-Enhance!)
    c2 = df[
        (df["Blur"] == 0)
        & (df["Collage"] == 0)
        & (df["Info"] == 0)
        & (df["Near"] == 1)
        & (df["luma_mean"].between(0.18, 0.30))
        & (df["underexposed_frac"] > 0.30)
        & (df["center_dark_coat_frac"] > 0.45)
        & (df["aspect_ratio"].between(0.75, 1.35))
    ].sort_values("underexposed_frac", ascending=False).iloc[0]

    # 3) Blurry / far-away pet (triggers Blur + Framing coaching!)
    c3 = df[
        (df["Blur"] == 1)
        & (df["Near"] == 0)
        & (df["Collage"] == 0)
        & (df["Info"] == 0)
        & (df["laplacian_center"] < df["laplacian_center"].quantile(0.15))
        & (df["aspect_ratio"].between(0.75, 1.45))
    ].sort_values("laplacian_center", ascending=True).iloc[0]

    # 4) Collage + Info shelter poster (triggers Collage + Text/Info diagnostics!)
    c4_pool = df[(df["Collage"] == 1) & (df["Info"] == 1) & (df["aspect_ratio"].between(0.7, 1.5))]
    if len(c4_pool) == 0:
        c4_pool = df[(df["Collage"] == 1) & (df["aspect_ratio"].between(0.7, 1.5))]
    c4 = c4_pool.sort_values("border_white_frac", ascending=False).iloc[0]

    selections = [
        ("sample_1_portrait.jpg", c1, "Sunny Portrait", "Mochi", "Cat", 6),
        ("sample_2_darkcoat.jpg", c2, "Dim Background (Enhance)", "Oreo", "Cat", 1),
        ("sample_3_blurry.jpg", c3, "Dark Cage Shot (Coaching)", "Kopi", "Cat", 1),
        ("sample_4_collage.jpg", c4, "Text Poster (Diag Alert)", "Kiara", "Dog", 2),
    ]

    manifest = []
    for fname, row, label, pet_name, species, color_id in selections:
        src = PAW_IMG_DIR / f"{row['Id']}.jpg"
        dst = SAMPLES_DIR / fname
        sz = save_resized_sample(src, dst)
        print(
            f"Sample {fname:24s} <- {row['Id'][:10]} | Paw={int(row['Pawpularity'])} "
            f"| Blur={int(row['Blur'])} Near={int(row['Near'])} Collage={int(row['Collage'])} Info={int(row['Info'])} "
            f"| size={sz}"
        )
        manifest.append({
            "id": row["Id"][:10],
            "label": label,
            "src": f"samples/{fname}",
            "petName": pet_name,
            "species": species,
            "colorId": color_id,
        })

    with open(SAMPLES_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nPackaged web/models ({total_bytes/1024:.1f} KB total JSON) + 4 CC0 samples in web/samples/")


if __name__ == "__main__":
    main()
