"""Model B (Browser-Side Pawpularity & Photo Quality Diagnostics) + Model C (dHash & Fraud Guard).

Extracts 36 pixel/compositional visual features + 64-bit dHash using an EXACT mathematical
specification replicated 1:1 in HTML5 Canvas JavaScript (128x128 RGB), enabling <20ms zero-server
photo scoring, real-time coaching, and stolen-photo duplicate detection in any browser!
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.train_adoption_model import export_lgb_booster_to_compact_json, predict_compact_json

PAW_CSV = Path("data/pawpularity_clean/train.csv")
PAW_IMG_DIR = Path("data/pawpularity_clean/train")
ADOPT_CSV = Path("data/adoption/petfinder-adoption-prediction/train/train.csv")
ART_DIR = Path("artifacts")
CHART_DIR = ART_DIR / "charts"

VISUAL_FEATURE_NAMES = [
    "aspect_ratio",
    "is_portrait",
    "is_square",
    "luma_mean",
    "luma_std",
    "luma_p10",
    "luma_p90",
    "underexposed_frac",
    "overexposed_frac",
    "sat_mean",
    "sat_std",
    "sat_high_frac",
    "colorfulness",
    "warmth_rb",
    "r_mean",
    "g_mean",
    "b_mean",
    "center_luma",
    "border_luma",
    "center_border_luma_diff",
    "center_sat",
    "border_sat",
    "center_border_color_dist",
    "laplacian_global",
    "laplacian_center",
    "laplacian_border",
    "focus_ratio",
    "edge_global",
    "edge_center",
    "edge_border",
    "edge_center_ratio",
    "border_white_frac",
    "border_dark_frac",
    "horiz_symmetry",
    "top_bottom_luma_diff",
    "center_dark_coat_frac",
]


def extract_visual_features_from_rgb(
    arr: np.ndarray,
    orig_w: int,
    orig_h: int,
) -> Tuple[np.ndarray, int]:
    """Extract 36 visual/compositional features + 64-bit dHash from 128x128 RGB uint8 array.

    Every arithmetic formula here is mirrored identically in web/app.js using HTML5 Canvas!
    """
    h, w, _ = arr.shape  # 128 x 128
    rgb = arr.astype(np.float32) / 255.0
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    # Luminance (Rec. 709)
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    luma_mean = float(luma.mean())
    luma_std = float(luma.std())
    luma_p10 = float(np.percentile(luma, 10))
    luma_p90 = float(np.percentile(luma, 90))
    underexp = float((luma < 0.08).mean())
    overexp = float((luma > 0.94).mean())

    # HSV saturation (max - min) / max
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-5, delta / np.maximum(cmax, 1e-5), 0.0)
    sat_mean = float(sat.mean())
    sat_std = float(sat.std())
    sat_high = float((sat > 0.45).mean())

    # Hasler-Susstrunk colorfulness
    rg = r - g
    yb = 0.5 * (r + g) - b
    colorfulness = float(
        math.sqrt(float(rg.var()) + float(yb.var()))
        + 0.3 * math.sqrt(float(rg.mean()) ** 2 + float(yb.mean()) ** 2)
    )
    r_mean = float(r.mean())
    g_mean = float(g.mean())
    b_mean = float(b.mean())
    warmth_rb = r_mean - b_mean

    # Center box (rows 32..96, cols 32..96) vs Outer border
    c_slice = (slice(32, 96), slice(32, 96))
    border_mask = np.ones((h, w), dtype=bool)
    border_mask[32:96, 32:96] = False

    center_luma = float(luma[c_slice].mean())
    border_luma = float(luma[border_mask].mean())
    cb_luma_diff = center_luma - border_luma

    center_sat = float(sat[c_slice].mean())
    border_sat = float(sat[border_mask].mean())

    # Subject-vs-background Euclidean RGB distance
    cr, cg, cb = float(r[c_slice].mean()), float(g[c_slice].mean()), float(b[c_slice].mean())
    br, bg, bb = float(r[border_mask].mean()), float(g[border_mask].mean()), float(b[border_mask].mean())
    cb_color_dist = math.sqrt((cr - br) ** 2 + (cg - bg) ** 2 + (cb - bb) ** 2)

    # Sharpness via discrete 4-neighbor Laplacian variance (log1p scaled for stability)
    lap = (
        luma[0:-2, 1:-1] + luma[2:, 1:-1] + luma[1:-1, 0:-2] + luma[1:-1, 2:]
        - 4.0 * luma[1:-1, 1:-1]
    )
    lap_sq = lap * lap
    lap_global = float(math.log1p(float(lap_sq.mean()) * 1000.0))
    lap_center = float(math.log1p(float(lap_sq[31:95, 31:95].mean()) * 1000.0))
    b_lap_mask = border_mask[1:-1, 1:-1]
    lap_border = float(math.log1p(float(lap_sq[b_lap_mask].mean()) * 1000.0))
    focus_ratio = (lap_center + 0.05) / (lap_border + 0.05)

    # Gradient / Edge energy (captures clutter, text overlays, collage borders!)
    gx = np.abs(luma[:, 1:] - luma[:, :-1])
    gy = np.abs(luma[1:, :] - luma[:-1, :])
    grad = 0.5 * (gx[:-1, :] + gy[:, :-1])
    edge_global = float(grad.mean())
    edge_center = float(grad[32:96, 32:96].mean())
    edge_border = float(grad[border_mask[:-1, :-1]].mean())
    edge_center_ratio = (edge_center + 0.005) / (edge_border + 0.005)

    # Collage / white-frame / dark-frame border indicators
    outer_ring = np.zeros((h, w), dtype=bool)
    outer_ring[:10, :] = True
    outer_ring[-10:, :] = True
    outer_ring[:, :10] = True
    outer_ring[:, -10:] = True
    border_white = float((luma[outer_ring] > 0.92).mean())
    border_dark = float((luma[outer_ring] < 0.08).mean())

    # Horizontal symmetry & vertical balance
    left_half = luma[:, :64]
    right_half = luma[:, 64:][:, ::-1]
    horiz_sym = float(1.0 - np.abs(left_half - right_half).mean())
    top_bottom_diff = float(luma[:64, :].mean() - luma[64:, :].mean())
    center_dark_coat = float((luma[c_slice] < 0.18).mean())

    ar = float(orig_w) / max(1.0, float(orig_h))
    is_portrait = 1.0 if ar < 0.9 else 0.0
    is_square = 1.0 if 0.9 <= ar <= 1.1 else 0.0

    # 64-bit dHash (9x8 luminance average downsampling)
    # 128x128 -> average into 8 rows x 9 cols blocks for exact JS reproducibility
    dhash = 0
    bit = 0
    for row_i in range(8):
        r0 = (row_i * 128) // 8
        r1 = ((row_i + 1) * 128) // 8
        vals = []
        for col_i in range(9):
            c0 = (col_i * 128) // 9
            c1 = ((col_i + 1) * 128) // 9
            vals.append(float(luma[r0:r1, c0:c1].mean()))
        for col_i in range(8):
            if vals[col_i] > vals[col_i + 1]:
                dhash |= (1 << bit)
            bit += 1

    feats = np.array(
        [
            ar, is_portrait, is_square,
            luma_mean, luma_std, luma_p10, luma_p90, underexp, overexp,
            sat_mean, sat_std, sat_high, colorfulness, warmth_rb,
            r_mean, g_mean, b_mean,
            center_luma, border_luma, cb_luma_diff,
            center_sat, border_sat, cb_color_dist,
            lap_global, lap_center, lap_border, focus_ratio,
            edge_global, edge_center, edge_border, edge_center_ratio,
            border_white, border_dark, horiz_sym, top_bottom_diff, center_dark_coat,
        ],
        dtype=np.float32,
    )
    return feats, dhash


def _process_one_image(img_path_str: str) -> Tuple[str, np.ndarray, int]:
    p = Path(img_path_str)
    with Image.open(p) as im:
        im = im.convert("RGB")
        ow, oh = im.size
        im_small = im.resize((128, 128), Image.Resampling.BILINEAR)
        arr = np.asarray(im_small, dtype=np.uint8)
    feats, dhash = extract_visual_features_from_rgb(arr, ow, oh)
    return p.stem, feats, dhash


def run_fraud_benchmark(df_adopt: pd.DataFrame, dhashes: np.ndarray, img_ids: List[str], img_paths: List[Path]) -> dict:
    """Validate Model C: (1) dHash perceptual duplicate detection & (2) listing spam/scam anomaly detection."""
    print("\n=== Model C: Perceptual dHash Stolen-Photo & Listing Fraud Guard ===")
    # 1. Real near-duplicates inside official 9,912 Pawpularity dataset + synthetic adversarial perturbations!
    # Check pairwise Hamming distance on 200 perturbed images vs 1,000 random non-matching images
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(img_paths), size=min(200, len(img_paths)), replace=False)

    pos_dists = []
    for idx in sample_idx:
        p = img_paths[idx]
        orig_h = int(dhashes[idx])
        with Image.open(p) as im:
            im = im.convert("RGB")
            # Simulate thief re-saving with slight brightness change + 5% crop!
            w, h = im.size
            crop = im.crop((int(w * 0.03), int(h * 0.03), int(w * 0.97), int(h * 0.97)))
            arr = np.asarray(crop.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32)
            arr = np.clip(arr * 1.08 + 5.0, 0, 255).astype(np.uint8)
        _, pert_h = extract_visual_features_from_rgb(arr, w, h)
        pos_dists.append(bin(orig_h ^ pert_h).count("1"))

    neg_dists = []
    for _ in range(2000):
        a, b = int(rng.integers(0, len(dhashes))), int(rng.integers(0, len(dhashes)))
        if a != b:
            neg_dists.append(bin(int(dhashes[a]) ^ int(dhashes[b])).count("1"))

    pos_arr = np.array(pos_dists)
    neg_arr = np.array(neg_dists)
    thresh = 10
    tp = int((pos_arr <= thresh).sum())
    fn = int((pos_arr > thresh).sum())
    fp = int((neg_arr <= thresh).sum())
    tn = int((neg_arr > thresh).sum())
    dhash_prec = tp / max(1, tp + fp)
    dhash_rec = tp / max(1, tp + fn)
    dhash_f1 = 2 * dhash_prec * dhash_rec / max(1e-9, dhash_prec + dhash_rec)
    print(
        f"  dHash Stolen-Photo Benchmark (thresh<={thresh} bits): "
        f"Prec={dhash_prec:.4f} | Rec={dhash_rec:.4f} | F1={dhash_f1:.4f} | FPR={fp/len(neg_arr):.4f}"
    )

    # Also detect exact/near-duplicate pairs natively present in the dataset (bucket by 16-bit prefixes!)
    prefix_buckets: Dict[int, List[int]] = {}
    seen_pairs = set()
    for i, dh in enumerate(dhashes):
        h_int = int(dh)
        for shift in (0, 16, 32, 48):
            key = (shift << 16) | ((h_int >> shift) & 0xFFFF)
            for prev_i in prefix_buckets.get(key, ()):
                if bin(h_int ^ int(dhashes[prev_i])).count("1") <= 6:
                    seen_pairs.add((prev_i, i))
            prefix_buckets.setdefault(key, []).append(i)
    native_dups = len(seen_pairs)
    print(f"  Native near-duplicate pairs (<=6 bits) discovered in {len(dhashes):,} clean images: {native_dups}")

    # 2. Listing Fundraising Fraud / Bot-Spam Anomaly Benchmark (Real listings vs Synthetic Attacks!)
    # Features: [fee, photo_amt, desc_len, desc_upper_ratio, desc_dup_sim, photo_dhash_hit, velocity_per_hr]
    real_sub = df_adopt.sample(n=1000, random_state=42).reset_index(drop=True)
    descs = real_sub["Description"].fillna("").astype(str).tolist()
    vec = TfidfVectorizer(max_features=2000, stop_words="english")
    tfidf = vec.fit_transform(descs)
    sim_mat = (tfidf @ tfidf.T).toarray()
    np.fill_diagonal(sim_mat, 0.0)
    real_max_sim = sim_mat.max(axis=1)

    def make_fraud_feats(fee, photo, dlen, upper, dsim, dhash_hit, vel):
        return np.column_stack([
            np.log1p(fee),
            photo,
            np.log1p(dlen),
            upper,
            dsim,
            dhash_hit,
            np.log1p(vel),
        ])

    X_real = make_fraud_feats(
        real_sub["Fee"].fillna(0).to_numpy(dtype=np.float32),
        real_sub["PhotoAmt"].fillna(0).to_numpy(dtype=np.float32),
        real_sub["Description"].fillna("").str.len().to_numpy(dtype=np.float32),
        real_sub["Description"].fillna("").apply(lambda s: sum(1 for c in s if c.isupper()) / max(1, len(s))).to_numpy(dtype=np.float32),
        real_max_sim,
        np.zeros(len(real_sub)),
        rng.uniform(0.1, 1.5, size=len(real_sub)),
    )

    # Generate 250 realistic adversarial attacks across 4 attack archetypes:
    # A) Stolen photo reuse (dhash_hit=1)
    # B) Copy-paste spam templates (dsim ~ 0.92, high velocity)
    # C) Fake emergency high-fee no-photo scam (fee ~ RM 1200-3500, photo=0, all-caps urgent spam)
    # D) Bot micro-farming burst (velocity ~ 15-50/hr, short generic desc)
    n_atk = 250
    X_atk_list = []
    # A: 70 stolen photo attacks
    X_atk_list.append(make_fraud_feats(
        rng.uniform(50, 600, 70), rng.integers(1, 4, 70), rng.uniform(60, 250, 70),
        rng.uniform(0.03, 0.15, 70), rng.uniform(0.15, 0.55, 70), np.ones(70), rng.uniform(1, 5, 70)
    ))
    # B: 60 copy-paste spam attacks
    X_atk_list.append(make_fraud_feats(
        rng.uniform(100, 800, 60), rng.integers(0, 3, 60), rng.uniform(80, 200, 60),
        rng.uniform(0.15, 0.55, 60), rng.uniform(0.82, 0.99, 60), rng.binomial(1, 0.4, 60), rng.uniform(4, 20, 60)
    ))
    # C: 60 inflated fake-vet-bill no-photo scams
    X_atk_list.append(make_fraud_feats(
        rng.uniform(900, 3500, 60), np.zeros(60), rng.uniform(25, 110, 60),
        rng.uniform(0.30, 0.85, 60), rng.uniform(0.20, 0.70, 60), np.zeros(60), rng.uniform(1, 6, 60)
    ))
    # D: 60 bot burst accounts
    X_atk_list.append(make_fraud_feats(
        rng.uniform(0, 200, 60), rng.integers(0, 2, 60), rng.uniform(10, 45, 60),
        rng.uniform(0.05, 0.25, 60), rng.uniform(0.50, 0.90, 60), rng.binomial(1, 0.3, 60), rng.uniform(12, 45, 60)
    ))
    X_atk = np.vstack(X_atk_list)

    # Fit IsolationForest purely on real listings (unsupervised!) + transparent weighted risk rule
    iso = IsolationForest(n_estimators=150, contamination=0.03, random_state=42)
    iso.fit(X_real[:700])
    X_eval = np.vstack([X_real[700:], X_atk])
    y_eval = np.concatenate([np.zeros(300), np.ones(n_atk)])

    iso_scores = -iso.decision_function(X_eval)
    iso_auc = float(roc_auc_score(y_eval, iso_scores))

    # Hybrid transparent score (exact formula deployed in browser!)
    # Features: [log_fee, photo, log_dlen, upper, dsim, dhash_hit, log_vel]
    def hybrid_fraud_score(X_m: np.ndarray) -> np.ndarray:
        s = (
            0.55 * X_m[:, 5]                                       # stolen photo dHash match
            + 0.35 * np.clip((X_m[:, 4] - 0.65) / 0.35, 0, 1)      # copy-paste spam text similarity
            + 0.30 * np.clip((X_m[:, 6] - 1.2) / 2.2, 0, 1)        # bot velocity burst
            + 0.25 * np.clip((X_m[:, 0] - 5.5) / 2.5, 0, 1) * (X_m[:, 1] <= 1)  # high fee + <=1 photo
            + 0.20 * np.clip((X_m[:, 3] - 0.25) / 0.45, 0, 1)      # ALL-CAPS spam shouting
            + 0.15 * (X_m[:, 2] < 3.4).astype(np.float32) * (X_m[:, 0] > 4.0)   # tiny desc + high fee
        )
        return np.clip(s, 0.0, 1.0)

    hyb_scores = hybrid_fraud_score(X_eval)
    hyb_auc = float(roc_auc_score(y_eval, hyb_scores))
    hyb_pred = (hyb_scores >= 0.35).astype(int)
    hyb_prec = float(precision_score(y_eval, hyb_pred))
    hyb_rec = float(recall_score(y_eval, hyb_pred))
    hyb_f1 = float(f1_score(y_eval, hyb_pred))
    print(
        f"  Fraud Anomaly Guard: Unsupervised IsolationForest AUC={iso_auc:.4f} | "
        f"Transparent Browser Hybrid Guard AUC={hyb_auc:.4f} (Prec={hyb_prec:.3f}, Rec={hyb_rec:.3f}, F1={hyb_f1:.3f})"
    )

    # Export 120 real reference dHashes as a compact watchlist in browser (demoing instant stolen-photo catch!)
    watchlist = [
        {"id": img_ids[i][:10], "dhash": f"{int(dhashes[i]):016x}"}
        for i in range(0, min(1200, len(img_ids)), 10)
    ]
    with open(ART_DIR / "fraud_guard_browser.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dhash_hamming_threshold": thresh,
                "watchlist_sample": watchlist,
                "benchmarks": {
                    "dhash_precision": round(dhash_prec, 4),
                    "dhash_recall": round(dhash_rec, 4),
                    "dhash_f1": round(dhash_f1, 4),
                    "dhash_fpr": round(fp / len(neg_arr), 4),
                    "native_near_dups_in_9912": native_dups,
                    "isoforest_auc": round(iso_auc, 4),
                    "hybrid_guard_auc": round(hyb_auc, 4),
                    "hybrid_guard_f1": round(hyb_f1, 4),
                },
            },
            f,
            separators=(",", ":"),
        )

    return {
        "dhash_precision": round(dhash_prec, 4),
        "dhash_recall": round(dhash_rec, 4),
        "dhash_f1": round(dhash_f1, 4),
        "dhash_fpr": round(fp / len(neg_arr), 4),
        "native_near_dups_in_9912": native_dups,
        "isoforest_auc": round(iso_auc, 4),
        "hybrid_guard_auc": round(hyb_auc, 4),
        "hybrid_guard_precision": round(hyb_prec, 4),
        "hybrid_guard_recall": round(hyb_rec, 4),
        "hybrid_guard_f1": round(hyb_f1, 4),
    }


def main():
    t0 = time.time()
    ART_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    df_p = pd.read_csv(PAW_CSV)
    # Locate image paths
    img_paths = [PAW_IMG_DIR / f"{pid}.jpg" for pid in df_p["Id"]]
    missing = [p for p in img_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} images in {PAW_IMG_DIR}, e.g. {missing[:3]}")

    print(f"Extracting 36 visual features + 64-bit dHash from {len(img_paths)} real PetFinder photos...", flush=True)
    feat_map: Dict[str, np.ndarray] = {}
    hash_map: Dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for stem, fvec, dh in ex.map(_process_one_image, [str(p) for p in img_paths], chunksize=64):
            feat_map[stem] = fvec
            hash_map[stem] = dh

    X_vis = np.vstack([feat_map[pid] for pid in df_p["Id"]]).astype(np.float32)
    dhashes = np.array([hash_map[pid] for pid in df_p["Id"]], dtype=np.uint64)
    y_paw = df_p["Pawpularity"].to_numpy(dtype=np.float32)
    meta_cols = [c for c in df_p.columns if c not in ("Id", "Pawpularity")]
    X_meta = df_p[meta_cols].to_numpy(dtype=np.float32)
    print(f"Feature extraction done in {time.time()-t0:.1f}s | X_vis shape={X_vis.shape}", flush=True)

    # Save extracted features cache so notebook can load instantly too!
    feat_df = pd.DataFrame(X_vis, columns=VISUAL_FEATURE_NAMES)
    feat_df.insert(0, "Id", df_p["Id"].values)
    feat_df["Pawpularity"] = y_paw
    feat_df.to_parquet(ART_DIR / "pawpularity_visual_features.parquet", index=False) if False else feat_df.to_csv(
        ART_DIR / "pawpularity_visual_features.csv", index=False
    )

    # ---------------- Model B1: Pawpularity Regression (5-Fold CV) ----------------
    print(f"\n=== Model B1: Pawpularity Regression (5-Fold CV on {len(df_p):,} Clean Real Photos) ===")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    paw_results = {}

    def eval_reg(name: str, oof: np.ndarray):
        rmse = float(math.sqrt(mean_squared_error(y_paw, oof)))
        corr = float(np.corrcoef(y_paw, oof)[0, 1]) if np.std(oof) > 1e-6 else 0.0
        # Top-20% vs Bottom-20% predicted Pawpularity lift
        k20 = int(0.20 * len(y_paw))
        top_m = float(y_paw[np.argsort(-oof)[:k20]].mean())
        bot_m = float(y_paw[np.argsort(oof)[:k20]].mean())
        paw_results[name] = {
            "rmse": round(rmse, 4),
            "pearson_r": round(corr, 4),
            "top20_mean_pawpularity": round(top_m, 2),
            "bottom20_mean_pawpularity": round(bot_m, 2),
            "top_vs_bottom_spread": round(top_m - bot_m, 2),
        }
        print(
            f"  [{name:32s}] RMSE={rmse:.4f} | r={corr:.4f} | "
            f"Top20%={top_m:.2f} vs Bot20%={bot_m:.2f} (spread={top_m - bot_m:+.2f})"
        )

    # 1. Mean baseline
    eval_reg("1_Mean_Baseline", np.full_like(y_paw, y_paw.mean()))

    # 2. Metadata-Only (12 official binary tags)
    oof_meta = np.zeros(len(y_paw))
    for tr, va in kf.split(X_meta):
        m = Ridge(alpha=100.0).fit(X_meta[tr], y_paw[tr])
        oof_meta[va] = m.predict(X_meta[va])
    eval_reg("2_Metadata_12Tags_Ridge", oof_meta)

    # 3. Visual-36 Ridge
    oof_vridge = np.zeros(len(y_paw))
    for tr, va in kf.split(X_vis):
        pipe = Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=300.0))])
        pipe.fit(X_vis[tr], y_paw[tr])
        oof_vridge[va] = pipe.predict(X_vis[va])
    eval_reg("3_Visual36_Ridge", oof_vridge)

    # 4. Browser-Compact LightGBM (90 trees, depth 4, leaves 10, strong regularization)
    oof_vlgb = np.zeros(len(y_paw))
    fi_paw = np.zeros(len(VISUAL_FEATURE_NAMES))
    for tr, va in kf.split(X_vis):
        reg = lgb.LGBMRegressor(
            n_estimators=90, learning_rate=0.03, num_leaves=10, max_depth=4,
            min_child_samples=100, subsample=0.8, colsample_bytree=0.75,
            reg_lambda=20.0, reg_alpha=3.0, random_state=42, verbose=-1
        )
        reg.fit(X_vis[tr], y_paw[tr])
        oof_vlgb[va] = reg.predict(X_vis[va])
        fi_paw += reg.booster_.feature_importance(importance_type="gain")
    eval_reg("4_Visual36_LGBM_BrowserCompact", oof_vlgb)

    # 5. Visual-36 + Metadata combined (reference upper check)
    X_comb = np.hstack([X_vis, X_meta])
    oof_comb = np.zeros(len(y_paw))
    for tr, va in kf.split(X_comb):
        reg = lgb.LGBMRegressor(
            n_estimators=90, learning_rate=0.04, num_leaves=15, max_depth=5,
            min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=42, verbose=-1
        )
        reg.fit(X_comb[tr], y_paw[tr])
        oof_comb[va] = reg.predict(X_comb[va])
    eval_reg("5_Visual36_Plus_Meta_LGBM", oof_comb)

    # ---------------- Model B2: Pixel-to-Photo-Quality Diagnostic Classifiers ----------------
    print("\n=== Model B2: Browser-Side Visual Photo Quality Diagnostics (5-Fold CV) ===")
    diag_targets = ["Blur", "Near", "Collage", "Info"]
    diag_metrics = {}
    diag_exported = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for col in diag_targets:
        yt = df_p[col].to_numpy(dtype=np.int32)
        oof_d = np.zeros(len(yt))
        for tr, va in skf.split(X_vis, yt):
            clf = lgb.LGBMClassifier(
                n_estimators=60, learning_rate=0.06, num_leaves=10, max_depth=4,
                min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=3.0, random_state=42, verbose=-1
            )
            clf.fit(X_vis[tr], yt[tr])
            oof_d[va] = clf.predict_proba(X_vis[va])[:, 1]
        auc = float(roc_auc_score(yt, oof_d))
        ap = float(average_precision_score(yt, oof_d))
        diag_metrics[col] = {"roc_auc": round(auc, 4), "pr_auc": round(ap, 4), "prevalence": round(float(yt.mean()), 4)}
        print(f"  [Diagnostic: {col:10s}] prevalence={yt.mean():.3f} | ROC-AUC={auc:.4f} | PR-AUC={ap:.4f}")

        # Fit full compact diagnostic model for browser export
        full_d = lgb.LGBMClassifier(
            n_estimators=60, learning_rate=0.06, num_leaves=10, max_depth=4,
            min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=3.0, random_state=42, verbose=-1
        )
        full_d.fit(pd.DataFrame(X_vis, columns=VISUAL_FEATURE_NAMES), yt)
        diag_exported[col.lower()] = export_lgb_booster_to_compact_json(full_d.booster_, "binary")

    # Fit final compact Pawpularity regressor on all clean images & verify exact export!
    final_paw = lgb.LGBMRegressor(
        n_estimators=90, learning_rate=0.03, num_leaves=10, max_depth=4,
        min_child_samples=100, subsample=0.8, colsample_bytree=0.75,
        reg_lambda=20.0, reg_alpha=3.0, random_state=42, verbose=-1
    )
    final_paw.fit(pd.DataFrame(X_vis, columns=VISUAL_FEATURE_NAMES), y_paw)
    paw_json = export_lgb_booster_to_compact_json(final_paw.booster_, "regression")

    py_pred = final_paw.predict(pd.DataFrame(X_vis[:200], columns=VISUAL_FEATURE_NAMES))
    js_pred = predict_compact_json(paw_json, X_vis[:200])
    max_err = float(np.max(np.abs(py_pred - js_pred)))
    print(f"\nPawpularity Export Verification: max_err={max_err:.2e}")
    assert max_err < 1e-2

    # Compute real empirical percentiles for Pawpularity & feature reference medians for coaching!
    paw_bundle = {
        "model_version": "pawpularity_visual36_v1",
        "feature_names": VISUAL_FEATURE_NAMES,
        "pawpularity_model": paw_json,
        "diagnostic_models": diag_exported,
        "score_percentiles": {
            str(q): round(float(np.percentile(oof_vlgb, q)), 2)
            for q in (5, 10, 25, 50, 75, 90, 95)
        },
        "feature_medians": {
            name: round(float(np.median(X_vis[:, i])), 4)
            for i, name in enumerate(VISUAL_FEATURE_NAMES)
        },
    }
    with open(ART_DIR / "pawpularity_model_browser.json", "w", encoding="utf-8") as f:
        json.dump(paw_bundle, f, separators=(",", ":"))
    size_kb = (ART_DIR / "pawpularity_model_browser.json").stat().st_size / 1024
    print(f"Saved artifacts/pawpularity_model_browser.json ({size_kb:.1f} KB)")

    # ---------------- Model C: Fraud & Stolen Photo Benchmark ----------------
    df_adopt = pd.read_csv(ADOPT_CSV)
    fraud_metrics = run_fraud_benchmark(df_adopt, dhashes, df_p["Id"].tolist(), img_paths)

    fi_ranked = sorted(
        zip(VISUAL_FEATURE_NAMES, (fi_paw / max(1e-9, fi_paw.sum())).tolist()),
        key=lambda kv: kv[1],
        reverse=True,
    )
    out_metrics = {
        "n_images": int(len(df_p)),
        "pawpularity_cv": paw_results,
        "diagnostics_cv": diag_metrics,
        "fraud_benchmarks": fraud_metrics,
        "top_visual_features": [{"feature": k, "share": round(v, 4)} for k, v in fi_ranked[:12]],
        "browser_bundle_kb": round(size_kb, 1),
    }
    with open(ART_DIR / "pawpularity_fraud_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out_metrics, f, indent=2)

    # Plot Model B charts
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    names_d = list(diag_metrics.keys())
    aucs_d = [diag_metrics[k]["roc_auc"] for k in names_d]
    bars = axes[0].bar(names_d, aucs_d, color=["#E06D3B", "#2D6A6A", "#4A7C59", "#C88D32"])
    axes[0].set_ylim(0.5, 1.0)
    axes[0].axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    axes[0].set_title("Model B2: Client-Side Visual Diagnostics (5-Fold ROC-AUC)")
    axes[0].set_ylabel("ROC-AUC")
    for bar, val in zip(bars, aucs_d):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    top10v = fi_ranked[:10][::-1]
    axes[1].barh([x[0] for x in top10v], [x[1] * 100 for x in top10v], color="#E06D3B")
    axes[1].set_title("Model B1: Top Visual Predictors of Pawpularity (Gain %)")
    axes[1].set_xlabel("Relative Gain Share (%)")
    axes[1].grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "model_b_diagnostics_importance.png")
    plt.close()


if __name__ == "__main__":
    main()
