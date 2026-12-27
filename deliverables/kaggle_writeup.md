# PawLift Studio: Zero-Server Multimodal AI Photo Coach & Shelter Urgency Fundraising for PetFinder.my

**Targeted Tracks:** Main Track | **Budget Deployment Award ($5,000)** | **Premium Feature Award ($5,000)**  
**Live Demo:** https://zwyuooo-oss.github.io/pawlift-studio/ | **Notebook:** https://www.kaggle.com/code/zwyuoo/pawlift-studio-ai-fur-good  
**Open-Source Repo (MIT):** https://github.com/zwyuooo-oss/pawlift-studio | **Demo Video (2:33):** https://youtu.be/8KHazkg4nkA

---

## 1. Problem & Product Flywheel

Animal-welfare fundraising faces two structural bottlenecks:
1. **Low charity conversion (<2%):** Static donation forms offer nothing joyful or shareable in return.
2. **Cloud AI cost burn:** Cloud Vision and LLM APIs consume **$20–$40 per 1,000 visitors**, draining 25%–45% of donations before shelters receive a Ringgit.

**PawLift Studio** fixes both via **100% client-side machine learning (`141 KB` compiled LightGBM + HTML5 Canvas, `$0.02 / 1,000 visitors`, `95.9%` net-to-shelter margin)**. Pet owners upload any photo for free, private `<20 ms` AI photo coaching, then optionally unlock a watermark-free **"Fur Good" Collectible Pet Card** for **RM 8–45 (~$1.80–$10.20)**. Every unlock directly sponsors a **matched high-urgency shelter twin** identified by our adoption-delay model, while a perceptual-hash and anomaly guard blocks stolen photos and bot spam before payouts release.

---

## 2. Data Science & Modeling (30% Weight)

All models were trained strictly on official Kaggle PetFinder datasets (**14,993** adoption listings across **5,595** unique rescuers + **9,885** deduplicated Pawpularity photos). Zero live PetFinder.my scraping was performed.

### Model A: Calibrated 100-Day Shelter Urgency & Stay Duration (`51.8 KB` JSON)
- **Objective:** Prioritize micro-sponsorships for pets likely to remain unadopted past 100 days (`AdoptionSpeed == 4`, `27.99%` base rate) and estimate stay days to price itemized care milestones (food, vaccination, sterilization).
- **Leakage-Safe Validation:** Because one rescuer posted `459` pets, random K-Fold leaks rescuer identity across splits. Using 5-Fold `StratifiedGroupKFold(groups=RescuerID)` without rescuer target encoding guarantees unseen-shelter generalization; naive `StratifiedKFold` exposed **`+0.0138` ROC-AUC leakage inflation (`0.7595` vs `0.7457`)**.

| Model (5-Fold CV) | ROC-AUC | PR-AUC | Brier | ECE | Top-20% Precision (Lift) |
|---|---:|---:|---:|---:|---:|
| Dummy Prior | 0.5000 | 0.2799 | 0.2016 | 0.0000 | 29.2% (1.04×) |
| Logistic Regression (42 feats) | 0.7308 | 0.5067 | 0.1742 | 0.0072 | 54.9% (1.96×) |
| LGBM Demographics Only | 0.7351 | 0.5123 | 0.1729 | 0.0069 | 55.7% (1.99×) |
| LGBM + Photos (No Text) | 0.7483 | 0.5267 | 0.1699 | 0.0075 | 56.9% (2.03×) |
| **Browser-Compact LGBM (51.8 KB)** | **0.7457** | **0.5240** | **0.1707** | **0.0175** | **56.4% (2.01×)** |
| Server-Large LGBM (300 trees) | 0.7469 | 0.5189 | 0.1706 | 0.0073 | 56.0% (2.00×) |
| *Audit: Naive StratifiedKFold* | *0.7595* | *0.5464* | *0.1673* | *0.0237* | *57.3% (2.05×)* |

Our compact browser model retains **99.8%** of server-scale AUC, doubles urgent funding precision (**2.01× lift**), predicts stay duration at **41.77-day MAE** (vs `45.45` baseline), and matches Python within `max_prob_err = 1.16e-5`.

- **Subgroup Audit & Causal Error Analysis:** Calibration holds across Dogs (`AUC 0.754`, actual `29.7%` vs pred `29.5%`), Cats (`AUC 0.732`, `26.0%` vs `26.6%`), Seniors (`AUC 0.743`), Mixed Breeds (`AUC 0.750`), and Non-KL States (`AUC 0.718`). Two honest limitations directly shaped the product:
  1. **Zero-Photo Cohort (`n=341`):** Unadopted risk spikes to `62.5%` (vs `24.5%` for `3+` photos), yet within-cohort AUC drops to `0.592` due to missing visual signal.
  2. **Observational Confounding:** Across `4,406` high-risk listings (`48.9%` baseline risk), adding `4+` photos lowers predicted risk to `44.7%` (`-4.2 pp`), and adding rich descriptions lowers it to `39.5%` (`-9.4 pp`). Conversely, flipping `Sterilized=Yes` *raised* predicted risk (`50.6%`) due to shelter-tenure confounding (older pets staying longer are more frequently sterilized). PawLift Studio therefore limits live counterfactual advice strictly to modifiable listing levers (photos and bio quality).

### Model B1 & B2: Browser-Exact 36-Feature Visual Studio (`89.1 KB` JSON)
An exact `128×128` RGB pipeline mirrored 1:1 in HTML5 Canvas extracts 36 visual/compositional features (exposure, colorfulness, center-vs-border contrast, Laplacian sharpness, focus ratio, edge energy, collage rings, symmetry, dark-coat fraction) across **9,885** deduplicated PetFinder photos:
- **Model B2 Actionable Visual Diagnostics (5-Fold Stratified CV):** **Collage AUC `0.9571`** (PR-AUC `0.7142`), **Text/Info Clutter AUC `0.8452`** (`0.4560`), **Close-Up Framing AUC `0.7728`** (`0.9485`), and **Blur AUC `0.6746`** (`0.1583`).
- **Model B1 Pawpularity Regression (Honest Semantic Ceiling):** Compact LightGBM achieves **RMSE `20.515`** (`r = 0.0903`, `max_err = 6.65e-5`), separating Top-20% vs Bottom-20% photos by **`+5.93` points** (`41.35` vs `35.42` — **7.0×** the official 12-tag metadata baseline `+0.85`). Reaching RMSE `~17.5` requires 100 MB+ GPU Vision Transformers for semantic breed/eye cues. Rather than incurring $30/1k GPU bills, PawLift pairs Pawpularity percentiles with Model B2's high-accuracy diagnostic coaching and luminance-adaptive 1-click Auto-Enhance.

### Model C: Perceptual 64-Bit `dHash` & Hybrid Fraud Guard (`5.7 KB` JSON)
- **Stolen-Photo Detection:** Across 200 image perturbations (crops, lighting, JPEG recompression) vs 2,000 random pairs at Hamming `<=10` bits: **Precision `100.0%`**, **Recall `95.0%`**, **F1 `0.9744`**, **0.00% FPR**. Live browser Canvas uploads verified **exact `0/64` Hamming distance** against Python hashes.
- **Listing Abuse & Bot Guard:** On 1,000 real listings + 250 synthetic attacks (stolen photos, copy-paste TF-IDF spam, no-photo emergency scams, bot velocity bursts): Unsupervised `IsolationForest` achieves **AUC `0.9841`**; our transparent browser Hybrid Guard achieves **AUC `0.9908`** (**Precision `96.4%`**, **Recall `84.8%`**, **F1 `0.902`**).

---

## 3. Impact, Viability & Safeguards (30% Weight)

- **Incentive-Aligned Monetization (Premium Feature):** Free `<20 ms` photo coaching and instant Collectible Card previews create genuine consumer delight before asking for money. Paying **RM 8** (3 meals), **RM 15** (1 week food), or **RM 45** (full vaccination) unlocks the clean HD card while sponsoring a matched high-urgency rescue twin.
- **Zero-CAC Sharing Loop:** Unlocked cards carry the sponsored shelter pet's name, state shelter, and `"Fur Good Edition"` stamp, turning WhatsApp/Instagram shares into organic PetFinder.my traffic.
- **Abuse Controls:** Model C auto-quarantines listings scoring `>=60/100`; production payouts disburse strictly to verified Malaysian NGOs or partner veterinary clinics via DuitNow/FPX escrow rather than personal accounts.

---

## 4. Live UX & Operating Unit Economics (30% Combined Weight)

### Fully Static Interactive Demo (`web/`)
Judges can test fresh inputs immediately across four tabs with zero backend:
1. **AI Photo Studio & Fur Good Card:** Drag-and-drop any unseen pet photo (or 4 official CC0 samples), inspect live `<20 ms` diagnostics, 64-bit `dHash`, coaching tips, 1-click Adaptive Smart Crop & Auto-Lighting, 3 card styles, matched shelter twin, and **Sandbox Checkout** unlocking clean HD PNG download + receipt.
2. **Shelter Urgency Optimizer:** Score any custom shelter listing with Model A, test modifiable counterfactual fixes, view auto-priced RM care milestones, and browse 30 curated high-urgency rescues.
3. **Anti-Fraud & Bot Guard:** Trigger 4 adversarial attack scenarios with live explainable component breakdowns.
4. **Benchmarks & Unit Economics:** Interactive traffic/conversion/donation sliders alongside all verified CV tables.

### Budget Deployment Economics (`10,000`-Trial Monte Carlo)
Static CDN hosting (Cloudflare/GitHub Pages) costs **`$0.02 / 1,000 visitors`** (`141 KB` cached models, `$0.00` GPU/LLM compute), with Malaysian FPX/DuitNow fees modeled at `2% + RM 0.30`:

| Scenario (10k Trials) | Gross / 1k | PawLift Net / 1k (`$0.02` infra) | PawLift Margin | Cloud Vision+LLM Net (`$30` infra) | Cloud Margin |
|---|---:|---:|---:|---:|---:|
| Conservative (1.5–3% conv) | $73.36 | **$70.29** | **95.9%** | $40.51 | 55.8% |
| **Base Case (3.5–6.5% conv)** | **$163.00** | **$156.22** | **95.9%** | $126.43 | 78.0% |
| Optimistic (7–11% conv) | $295.37 | **$283.18** | **95.9%** | $253.05 | 86.0% |

At **50,000 monthly visitors** (base case), PawLift yields **$93,732/year (`RM 412,421/year`)** net shelter funding on **$12/year** of infrastructure (~**9,165 vaccinations/year**, **0.0%** operating-loss risk).
