# 🐾 PawLift Studio — Zero-Server AI Fundraising & Photo Coach for PetFinder.my

[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![Inference](https://img.shields.io/badge/ML%20Inference-100%25%20In--Browser%20(%3C20ms)-d96338.svg)](#architecture)
[![Infra Cost](https://img.shields.io/badge/Infra%20Cost-%240.02%20%2F%201k%20Users-257a4c.svg)](#unit-economics)

Open-source submission for the **Kaggle PetFinder.my - AI Fur Good** competition targeting the **Main Track**, **Budget Deployment Award ($5,000)**, and **Premium Feature Award ($5,000)**.

- **Live Working Demo (Zero Server / $0 Cost):** https://zwyuooo-oss.github.io/pawlift-studio/
- **Walkthrough Video (2:33 HD Demo):** https://youtu.be/8KHazkg4nkA
- **Public Kaggle Notebook:** https://www.kaggle.com/code/zwyuoo/pawlift-studio-ai-fur-good
- **Open-Source Repo (MIT):** https://github.com/zwyuooo-oss/pawlift-studio

![PawLift Studio Live Web App](artifacts/charts/pawlift_live_demo_screenshot.png)

---

## Why PawLift Studio?

1. **Higher Donor Conversion (Premium Feature):** Turns pet photos into instant, private AI photo coaching and a **RM 8–45 ($1.80–$10.20) Collectible "Fur Good" Pet Card** whose proceeds 100% sponsor a matched high-urgency shelter twin.
2. **Near-Zero Operating Cost (Budget Deployment):** All trained LightGBM ensembles (`51.8 KB` Model A + `89.1 KB` Model B1/B2) and 64-bit perceptual `dHash` + Anti-Fraud guard (`5.7 KB`) run **100% client-side in vanilla JavaScript + HTML5 Canvas** (`141 KB` ML inference bundle, `<20 ms` inference, `$0.02 / 1,000 visitors`, **95.9% net-to-shelter margin**).
3. **Full Compliance:** Trained strictly on official Kaggle PetFinder datasets (`14,993` adoption records + `9,885` deduplicated Pawpularity photos). Zero scraping of live PetFinder.my; sandbox checkout only.

---

## Verified Machine Learning Benchmarks

| Component | Dataset & Validation | Primary Verified Metrics | Browser Payload |
|---|---|---|---|
| **Model A: 100-Day Urgency Risk** | 14,993 PetFinder listings<br>5-Fold `StratifiedGroupKFold(groups=RescuerID)` | **ROC-AUC `0.7457`**, PR-AUC `0.5240`, ECE `0.0175`<br>**2.01× Top-20% precision lift** (`99.8%` of server-large LGBM)<br>Caught `+0.0138` AUC leakage under naive K-Fold | `51.8 KB` JSON<br>(`max_err = 1.16e-5`) |
| **Model A: Expected Stay Days** | 14,993 PetFinder listings (5-Fold GroupCV) | **MAE `41.77` days** (vs `45.45` baseline) | Included above |
| **Model B2: Visual Quality Diagnostics** | 9,885 clean PetFinder photos (5-Fold Stratified CV) | **Collage AUC `0.9571`** • **Text/Info AUC `0.8452`**<br>**Close-up `Near` AUC `0.7728`** • **Blur AUC `0.6746`** | `89.1 KB` JSON |
| **Model B1: Visual Pawpularity** | 9,885 clean PetFinder photos (5-Fold CV) | RMSE `20.515`, `r = 0.0903`, **Top-20% vs Bot-20% `+5.93`**<br>(7× official 12-tag metadata baseline `+0.85`) | Included above<br>(`max_err = 6.65e-5`) |
| **Model C: `dHash` & Fraud Guard** | 200 image perturbations + 1,000 real & 250 attack listings | **Stolen-Photo `dHash` F1 `0.9744`** (Prec `100%`, Rec `95%`, FPR `0%`)<br>**Hybrid Fraud Guard AUC `0.9908`** (IsoForest `0.9841`) | `5.7 KB` JSON<br>(`0/64` JS-Python drift) |

---

## Unit Economics (`10,000`-Trial Monte Carlo)

| Scenario | Gross / 1k Visitors | PawLift Net / 1k (`$0.02` infra) | PawLift Margin | Cloud Vision+LLM Net (`$30` infra) | Cloud Margin |
|---|---:|---:|---:|---:|---:|
| Conservative (1.5–3% conv) | $73.36 | **$70.29** | **95.9%** | $40.51 | 55.8% |
| **Base Case (3.5–6.5% conv)** | **$163.00** | **$156.22** | **95.9%** | $126.43 | 78.0% |
| Optimistic (7–11% conv) | $295.37 | **$283.18** | **95.9%** | $253.05 | 86.0% |

At **50,000 monthly visitors** (base case), PawLift generates **$93,732/year (`RM 412,421/year`)** net to shelters on **$12/year** of static CDN hosting (~**9,165 vaccinations/year**).

---

## Quick Start & 1-Click Static Deployment

### Run Locally (Zero Dependencies Required for Frontend!)
```bash
python -m http.server 8765 --directory web
# Open http://localhost:8765
```

### Deploy Free Live Demo (Zero Server / $0 Monthly Cost)
Because `web/` is 100% self-contained static HTML/CSS/JS + JSON models:
- **GitHub Pages:** Push this repo to GitHub → *Settings → Pages → Deploy from branch* (or point Cloudflare Pages / Vercel Root Directory to `web/`).
- **Cloudflare Pages:** Connect GitHub repo → Build command: *(leave blank)* → Output directory: `web`.
- **Vercel:** `npx vercel web --prod`.

### Reproduce All ML Training, Economics & Notebook From Scratch
```bash
uv venv && uv pip install numpy pandas scikit-learn lightgbm scipy pillow matplotlib seaborn nbformat tqdm kaggle
# Download official datasets into data/ (see src/train_adoption_model.py & src/train_pawpularity_and_fraud.py)
python src/train_adoption_model.py
PYTHONPATH=. python src/train_pawpularity_and_fraud.py
python src/unit_economics.py
python src/package_web_assets.py
python src/build_kaggle_notebook.py
```

---

## Project Structure

```text
petfinder-ai-fur-good/
├── web/                                   # 100% static deployable web application (GitHub/Cloudflare Pages)
│   ├── index.html                         # 4-tab responsive UI (Photo Studio, Urgency Optimizer, Anti-Fraud, Economics)
│   ├── styles.css                         # Editorial terracotta & botanical teal design system
│   ├── ml_engine.js                       # 1:1 JS port of LightGBM tree evaluator, 36-feat Canvas CV, 64-bit dHash & Fraud Guard
│   ├── app.js                             # Interactive controller, Collectible Card renderer & sandbox checkout
│   ├── models/                            # Exported browser ML JSON bundles & metrics (181 KB total)
│   └── samples/                           # 4 curated official CC0 PetFinder sample photos + manifest.json
├── src/                                   # Reproducible Python ML & simulation pipeline
│   ├── train_adoption_model.py            # Model A (5-Fold StratifiedGroupKFold, leakage audit, counterfactuals, JSON export)
│   ├── train_pawpularity_and_fraud.py     # Model B1/B2 (36-feat Canvas-exact CV) + Model C (dHash + Fraud benchmark)
│   ├── unit_economics.py                  # 10,000-trial Monte Carlo simulator vs Cloud Vision+LLM
│   ├── package_web_assets.py              # Copies exported JSONs + curated CC0 samples to web/
│   └── build_kaggle_notebook.py           # Generates & executes notebooks/pawlift_studio_ai_fur_good.ipynb
├── notebooks/
│   └── pawlift_studio_ai_fur_good.ipynb   # Public Kaggle Notebook with executed outputs & embedded charts
├── deliverables/
│   ├── kaggle_writeup.md                  # Competition Writeup (<1,500 words, rubric-aligned)
│   └── demo_video_script.md               # 2:40 (<=3 min) walkthrough video storyboard & voiceover script
├── artifacts/charts/                      # Publication-grade validation & unit-economics charts
└── LICENSE                                # MIT License
```
