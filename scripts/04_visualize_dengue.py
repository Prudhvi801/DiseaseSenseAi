from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

merged = gpd.read_file(
    ROOT /
    "data/interim/merged_wards.geojson"
)

fig, ax = plt.subplots(figsize=(12,12))

merged.plot(
    column="Dengue_Cases",
    cmap="Reds",
    linewidth=0.5,
    edgecolor="black",
    legend=True,
    ax=ax
)

ax.set_title(
    "Average Dengue Cases by Ward",
    fontsize=18
)

ax.axis("off")

plt.tight_layout()

plt.show()