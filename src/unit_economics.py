"""Monte Carlo Unit Economics & Operating Cost Margin Simulator for PawLift Studio.

Compares PawLift's zero-server browser-edge architecture against a typical cloud Vision/LLM
architecture across 10,000 Monte Carlo trials per 1,000 active visitors (Malaysia RM & USD).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ART_DIR = Path("artifacts")
CHART_DIR = ART_DIR / "charts"


def simulate_unit_economics(n_trials: int = 10_000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)

    # Base assumptions per 1,000 visitors (Malaysia PetFinder.my context, 1 USD = 4.40 RM):
    # - Users who upload a pet photo & test free Pawpularity Coach: 60%–80%
    # - Conversion to RM 8-25 Collectible Card / Shelter Micro-Sponsorship:
    #     Pessimistic: 1.5% - 3.0% | Base: 3.5% - 6.5% | Optimistic: 7.0% - 11.0%
    # - Avg micro-donation / card unlock: RM 10 - RM 18 (~$2.27 - $4.09 USD)
    # - Payment gateway fee (Malaysia DuitNow QR / FPX / Stripe): 1.5% - 2.5% + RM 0.30/txn
    # - Static hosting + browser-edge ML inference: $0.00 - $0.05 per 1,000 visitors (Cloudflare/GitHub Pages)
    # - Typical Cloud Vision + LLM API competitor: $0.015 - $0.045 per user = $15 - $45 per 1,000 visitors!

    usd_per_rm = 1.0 / 4.40
    scenarios = {}

    for label, conv_lo, conv_hi in [
        ("conservative", 0.015, 0.030),
        ("base", 0.035, 0.065),
        ("optimistic", 0.070, 0.110),
    ]:
        conv = rng.uniform(conv_lo, conv_hi, n_trials)
        donors = 1000.0 * conv
        avg_rm = rng.triangular(8.0, 12.0, 25.0, n_trials)
        gross_rm = donors * avg_rm
        gross_usd = gross_rm * usd_per_rm

        # Payment processing cost (realistic Malaysian FPX/Stripe blend)
        pay_fee_rm = gross_rm * rng.uniform(0.015, 0.025, n_trials) + donors * 0.30
        pay_fee_usd = pay_fee_rm * usd_per_rm

        # PawLift Browser-Edge infra cost per 1,000 users (static CDN bandwidth ~1.5 GB @ $0.00-$0.02)
        edge_infra_usd = rng.uniform(0.00, 0.04, n_trials)
        edge_net_usd = gross_usd - pay_fee_usd - edge_infra_usd
        edge_margin = edge_net_usd / np.maximum(gross_usd, 1e-6)

        # Typical Cloud Vision + LLM API competitor cost per 1,000 users (70% run 2-3 API calls)
        cloud_infra_usd = rng.uniform(18.0, 42.0, n_trials)
        cloud_net_usd = gross_usd - pay_fee_usd - cloud_infra_usd
        cloud_margin = cloud_net_usd / np.maximum(gross_usd, 1e-6)

        scenarios[label] = {
            "donors_per_1k_mean": round(float(donors.mean()), 1),
            "gross_usd_per_1k_median": round(float(np.median(gross_usd)), 2),
            "gross_rm_per_1k_median": round(float(np.median(gross_rm)), 1),
            "pawlift_infra_usd_per_1k": round(float(edge_infra_usd.mean()), 3),
            "pawlift_pay_fee_usd_per_1k": round(float(pay_fee_usd.mean()), 2),
            "pawlift_net_usd_per_1k_median": round(float(np.median(edge_net_usd)), 2),
            "pawlift_net_usd_p10_p90": [
                round(float(np.percentile(edge_net_usd, 10)), 2),
                round(float(np.percentile(edge_net_usd, 90)), 2),
            ],
            "pawlift_net_margin_pct": round(float(np.median(edge_margin) * 100), 2),
            "cloud_llm_infra_usd_per_1k": round(float(cloud_infra_usd.mean()), 2),
            "cloud_llm_net_usd_per_1k_median": round(float(np.median(cloud_net_usd)), 2),
            "cloud_llm_net_margin_pct": round(float(np.median(cloud_margin) * 100), 2),
            "cloud_loss_prob_pct": round(float((cloud_net_usd < 0).mean() * 100), 1),
            "pawlift_loss_prob_pct": round(float((edge_net_usd < 0).mean() * 100), 2),
        }

    # Annual projection for PetFinder.my scale (50,000 monthly active visitors = 600k/yr)
    base_net_per_1k = scenarios["base"]["pawlift_net_usd_per_1k_median"]
    annual_projection = {
        "assumed_monthly_visitors": 50_000,
        "annual_visitors": 600_000,
        "projected_annual_net_usd": round(base_net_per_1k * 600, 0),
        "projected_annual_net_rm": round(base_net_per_1k * 600 * 4.40, 0),
        "projected_annual_infra_usd": round(scenarios["base"]["pawlift_infra_usd_per_1k"] * 600, 2),
        "equivalent_pet_vaccinations_funded": int(round((base_net_per_1k * 600 * 4.40) / 45.0)),
    }

    out = {"scenarios": scenarios, "annual_projection": annual_projection}
    ART_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    with open(ART_DIR / "unit_economics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # Chart
    labels = ["Conservative\n(1.5–3% conv)", "Base Case\n(3.5–6.5% conv)", "Optimistic\n(7–11% conv)"]
    keys = ["conservative", "base", "optimistic"]
    edge_vals = [scenarios[k]["pawlift_net_usd_per_1k_median"] for k in keys]
    cloud_vals = [scenarios[k]["cloud_llm_net_usd_per_1k_median"] for k in keys]
    edge_margins = [scenarios[k]["pawlift_net_margin_pct"] for k in keys]
    cloud_margins = [scenarios[k]["cloud_llm_net_margin_pct"] for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    x = np.arange(len(labels))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, edge_vals, w, label="PawLift Browser-Edge ($0.02/1k)", color="#2D6A6A")
    b2 = axes[0].bar(x + w / 2, cloud_vals, w, label="Cloud Vision+LLM API ($30/1k)", color="#C95D4E")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Median Net Funds Raised (USD / 1,000 Visitors)")
    axes[0].set_title("Net Shelter Funding per 1,000 Users (10,000 MC Trials)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)
    for bar, v in zip(b1, edge_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 4, f"${v:.0f}", ha="center", fontweight="bold")
    for bar, v in zip(b2, cloud_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, max(v, 0) + 4, f"${v:.0f}", ha="center")

    b3 = axes[1].bar(x - w / 2, edge_margins, w, label="PawLift Browser-Edge", color="#2D6A6A")
    b4 = axes[1].bar(x + w / 2, cloud_margins, w, label="Cloud Vision+LLM API", color="#C95D4E")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Net-to-Shelter Margin (%)")
    axes[1].set_title("Fundraising Efficiency Margin (%)")
    axes[1].set_ylim(0, 120)
    axes[1].legend(loc="upper center", ncol=2, frameon=True)
    axes[1].grid(axis="y", alpha=0.25)
    for bar, v in zip(b3, edge_margins):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold")
    for bar, v in zip(b4, cloud_margins):
        axes[1].text(bar.get_x() + bar.get_width() / 2, max(v, 0) + 1.5, f"{v:.1f}%", ha="center")

    plt.tight_layout()
    plt.savefig(CHART_DIR / "unit_economics_comparison.png")
    plt.close()

    print("=== Monte Carlo Unit Economics (10,000 trials per scenario) ===")
    for k, v in scenarios.items():
        print(
            f"  {k:12s}: Gross=${v['gross_usd_per_1k_median']:6.2f}/1k | "
            f"PawLift Net=${v['pawlift_net_usd_per_1k_median']:6.2f} ({v['pawlift_net_margin_pct']:.1f}% margin, $0.02 infra) vs "
            f"Cloud LLM Net=${v['cloud_llm_net_usd_per_1k_median']:6.2f} ({v['cloud_llm_net_margin_pct']:.1f}% margin)"
        )
    print("Annual Projection (50k MAU):", annual_projection)
    return out


if __name__ == "__main__":
    simulate_unit_economics()
