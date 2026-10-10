"""
Step 6 of the FARS paper: journal-style figures (same style as the first paper).

  Figure 1  Year-by-year West vs rest, all deaths and 45+ mph roads   (robust_eventstudy.csv)
  Figure 2  Extra West rise by crash type, forest plot               (did_results.csv)
  Figure 3  Change in pedestrian death rate by state                 (state_rates.csv)

Run after fars_rates.py, fars_did.py and fars_robust.py:
    python fars_figures.py
Output: figures/FigureN.tif, .pdf, .png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.linewidth": 0.8, "axes.grid": False,
    "legend.frameon": False, "savefig.dpi": 600,
})
WEST_C, REST_C, MID = "#d55e00", "#0072b2", "#777777"


def clean(ax):
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=3, width=0.8)


def save(fig, name):
    kw = {"bbox_inches": "tight", "pad_inches": 0.05}
    fig.savefig(OUT / f"{name}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"}, **kw)
    fig.savefig(OUT / f"{name}.pdf", **kw)
    fig.savefig(OUT / f"{name}.png", dpi=200, **kw)
    plt.close(fig)
    print(f"Saved {name}")


# ---------- Figure 1: event study ----------
es = pd.read_csv(BASE / "robust_eventstudy.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
for ax, (oname, letter) in zip(axes, [("All pedestrian deaths", "a"), ("Speed limit 45+ mph", "b")]):
    s = es[es["Outcome"] == oname].sort_values("Year")
    ax.axvspan(2019.5, 2021.5, color="#e6e6e6", zorder=0, linewidth=0)
    ax.axhline(1, color=MID, linewidth=0.8, linestyle="--")
    ax.errorbar(s["Year"], s["Ratio"], yerr=[s["Ratio"] - s["CI low"], s["CI high"] - s["Ratio"]],
                color="black", marker="o", markersize=3.5, linewidth=1.1, elinewidth=0.7, capsize=2)
    ax.set_xticks(range(2016, 2025))
    ax.set_xticklabels([str(y) for y in range(2016, 2025)], rotation=45)
    ax.set_title(f"({letter}) {'All pedestrian deaths' if letter == 'a' else 'Roads with speed limit 45+ mph (72+ km/h)'}",
                 loc="left", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Year")
    clean(ax)
axes[0].set_ylabel("West vs rest of U.S., ratio\nrelative to 2019 (95% CI)")
fig.tight_layout(w_pad=1.5)
save(fig, "Figure1")

# ---------- Figure 2: forest plot by crash type ----------
d = pd.read_csv(BASE / "did_results.csv")
order = ["All pedestrian deaths", "Dark", "Daylight, dawn or dusk", "Speed limit 45+ mph",
         "Speed limit under 45 mph", "Dark AND 45+ mph", "Struck by SUV or pickup",
         "Struck by other vehicle", "Hit-and-run", "Urban", "Rural"]
labels = {"Speed limit 45+ mph": "Speed limit 45+ mph (72+ km/h)",
          "Speed limit under 45 mph": "Speed limit under 45 mph (<72 km/h)",
          "Dark AND 45+ mph": "Dark and 45+ mph (72+ km/h)"}
d = d.set_index("Crash type").loc[order].reset_index()
fig, ax = plt.subplots(figsize=(3.5, 3.6))
y = np.arange(len(d))[::-1]
ax.axvline(1, color=MID, linewidth=0.8, linestyle="--")
sig = d["95% CI low"] > 1
ax.errorbar(d["Extra West rise (ratio)"], y,
            xerr=[d["Extra West rise (ratio)"] - d["95% CI low"], d["95% CI high"] - d["Extra West rise (ratio)"]],
            fmt="none", ecolor="black", elinewidth=0.8, capsize=2)
ax.scatter(d["Extra West rise (ratio)"], y, s=18, zorder=3, edgecolor="black", linewidth=0.8,
           c=np.where(sig, "black", "white"))
ax.set_yticks(y)
ax.set_yticklabels([labels.get(t, t) for t in d["Crash type"]])
ax.set_xlabel("Extra rise in the West (ratio of rate ratios, 95% CI)")
ax.tick_params(axis="y", length=0)
clean(ax)
ax.spines["left"].set_visible(False)
fig.tight_layout()
save(fig, "Figure2")

# ---------- Figure 3: state rate change ----------
st = pd.read_csv(BASE / "state_rates.csv")
st = st[st["DEATHS_POST"].notna() & (st["RATE_PRE"] > 0)].sort_values("RATE_CHANGE")
fig, ax = plt.subplots(figsize=(3.5, 7.2))
y = np.arange(len(st))
colors = np.where(st["REGION"] == "West", WEST_C, "#bdbdbd")
ax.barh(y, st["RATE_CHANGE"], color=colors, height=0.7)
ax.axvline(0, color="black", linewidth=0.6)
ax.set_yticks(y)
ax.set_yticklabels(st["NAME"], fontsize=6.5)
ax.set_xlabel("Change in pedestrian deaths per 100,000 people\n(2022–2024 vs 2016–2019)")
ax.tick_params(axis="y", length=0)
clean(ax)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=WEST_C, label="West"), Patch(color="#bdbdbd", label="Rest of U.S.")],
          loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
fig.tight_layout()
save(fig, "Figure3")
print(f"\nAll figures saved in: {OUT}")
