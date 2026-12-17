from pathlib import Path
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Point

coordinates = [(1, 2), (3, 4), (5, 6)]
labels = ["Nokta 1", "Nokta 2", "Nokta 3"]
points = [Point(coord) for coord in coordinates]

gdf = gpd.GeoDataFrame({"ad": labels, "geometry": points}, crs="EPSG:4326")
print(gdf)

fig, ax = plt.subplots(figsize=(6, 6))
gdf.plot(ax=ax, color="crimson", markersize=80, edgecolor="black")

for _, row in gdf.iterrows():
    ax.annotate(
        row["ad"],
        xy=(row.geometry.x, row.geometry.y),
        xytext=(6, 6),
        textcoords="offset points",
        fontsize=9,
    )

ax.set_title("Nokta Geometrileri")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()

out_path = Path(__file__).resolve().parent.parent / "noktalar.png"
plt.savefig(out_path, dpi=150)
print("Kaydedildi:", out_path)