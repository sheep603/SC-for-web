"""Plot the finite Web distortion-cost-confidentiality region data."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "results" / "web_region" / "MSMARCO_Web_3D_all_6561_encodings.csv"
OUT = PROJECT_ROOT / "results" / "web_region" / "figures"


def load_points():
    if not DATA.exists():
        raise FileNotFoundError(
            f"{DATA} not found; first run secrecy_region.py, web_search.py, and prepare_region.py"
        )
    with DATA.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No data rows found in {DATA}")
    return rows


def main():
    rows = load_points()
    cost = [float(r["cost_L"]) for r in rows]
    distortion = [float(r["distortion_D_L"]) for r in rows]
    secrecy = [float(r["secrecy_advantage_S_e"]) for r in rows]
    pareto = [int(r.get("is_pareto", "0")) == 1 for r in rows]
    OUT.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(9, 7), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        [x for x, keep in zip(cost, pareto) if not keep],
        [x for x, keep in zip(distortion, pareto) if not keep],
        [x for x, keep in zip(secrecy, pareto) if not keep],
        s=9, alpha=0.16, color="#9AA6B2", label="Other achievable encodings",
        depthshade=False,
    )
    ax.scatter(
        [x for x, keep in zip(cost, pareto) if keep],
        [x for x, keep in zip(distortion, pareto) if keep],
        [x for x, keep in zip(secrecy, pareto) if keep],
        s=24, alpha=0.9, color="#D77A61", edgecolors="white", linewidths=0.25,
        label="Pareto-nondominated encodings", depthshade=False,
    )
    ax.set_xlabel("Communication cost $L$", labelpad=9)
    ax.set_ylabel("Semantic distortion $D_L$", labelpad=9)
    ax.set_zlabel("Confidentiality $S_e$", labelpad=8)
    ax.set_title("Finite Web distortion-cost-confidentiality region", pad=16)
    ax.legend(loc="upper left", frameon=True)
    ax.view_init(elev=24, azim=-55)
    fig.savefig(OUT / "web_3d_region.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "web_3d_region.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Plotted {len(rows)} encodings from {DATA}; outputs: {OUT}")


if __name__ == "__main__":
    main()
