from pathlib import Path
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import LineString, Point, Polygon


def aciklik_acisi_derece(p1: Point, p2: Point) -> float:
    """Kuzeyden (Y+) saat yönünde 0-360 derece açıklık (semt) açısı."""
    dx = p2.x - p1.x
    dy = p2.y - p1.y
    aci = np.degrees(np.arctan2(dx, dy))
    return float(aci % 360.0)


def mesafe_metre(p1: Point, p2: Point) -> float:
    return float(p1.distance(p2))


def poligon_ic_acilari(poly: Polygon) -> list[float]:
    """Kapalı poligonun köşe noktalarındaki iç açıları derece cinsinden döndürür."""
    coords = list(poly.exterior.coords)[:-1]
    n = len(coords)
    if n < 3:
        return []

    signed_area = sum(
        coords[i][0] * coords[(i + 1) % n][1] - coords[(i + 1) % n][0] * coords[i][1]
        for i in range(n)
    )
    pts = coords if signed_area > 0 else list(reversed(coords))

    ic_acilar = []
    for i in range(n):
        prev_p = np.array(pts[(i - 1) % n])
        curr_p = np.array(pts[i])
        next_p = np.array(pts[(i + 1) % n])

        v1 = prev_p - curr_p
        v2 = next_p - curr_p
        cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        angle = np.degrees(np.arccos(cos_theta))

        cross_z = v1[0] * v2[1] - v1[1] * v2[0]
        if cross_z < 0:
            angle = 360.0 - angle
        ic_acilar.append(round(float(angle), 2))
    return ic_acilar


def noktalari_yukle(geojson_yolu: Path) -> gpd.GeoDataFrame:
    if not geojson_yolu.exists():
        raise FileNotFoundError(f"GeoJSON bulunamadı: {geojson_yolu}")

    gdf = gpd.read_file(geojson_yolu)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")

    # Çoklu geometrileri tekil noktalara aç
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)
    gdf = gdf[gdf.geometry.geom_type == "Point"].reset_index(drop=True)

    if len(gdf) < 3:
        raise ValueError(f"Poligon ve açı hesabı için en az 3 nokta gerekli, bulunan: {len(gdf)}")

    # Etiket sütunu varsa kullan, yoksa N1, N2... üret
    etiket_kolonu = next((c for c in ["ad", "name", "title", "id"] if c in gdf.columns), None)
    if etiket_kolonu:
        gdf["etiket"] = [
            str(val) if pd.notna(val) and str(val).strip() else f"N{i+1}"
            for i, val in enumerate(gdf[etiket_kolonu])
        ]
    else:
        gdf["etiket"] = [f"N{i+1}" for i in range(len(gdf))]

    return gdf.to_crs("EPSG:32635")


def main() -> None:
    proje_koku = Path(__file__).resolve().parent.parent
    geojson_yolu = proje_koku / "data" / "secilen_noktalar.geojson"

    gdf_nokta = noktalari_yukle(geojson_yolu)
    isimler = list(gdf_nokta["etiket"])
    geometriler = list(gdf_nokta.geometry)

    print(f"Toplam {len(geometriler)} nokta yüklendi (EPSG:32635):")
    for ad, pt in zip(isimler, geometriler):
        print(f"  {ad}: E={pt.x:.2f} m, N={pt.y:.2f} m")

    acik_hat = LineString(geometriler)
    kapali_poligon = Polygon(geometriler)

    print("\n--- Kenar Mesafeleri ve Açıklık Açıları ---")
    for a, b, p1, p2 in zip(isimler[:-1], isimler[1:], geometriler[:-1], geometriler[1:]):
        d = mesafe_metre(p1, p2)
        az = aciklik_acisi_derece(p1, p2)
        print(f"{a} -> {b} | Mesafe: {d:.2f} m | Açıklık Açısı: {az:.2f}°")

    print("\n--- Kapalı Poligon Özellikleri ---")
    print(f"Geçerli Poligon mu?: {kapali_poligon.is_valid}")
    print(f"Alan: {kapali_poligon.area:.2f} m²")
    print(f"Çevre: {kapali_poligon.length:.2f} m")
    print(f"İç Açılar ({len(geometriler)} köşe): {poligon_ic_acilari(kapali_poligon)}")

    fig, ax = plt.subplots(figsize=(7, 7))
    if kapali_poligon.is_valid and not kapali_poligon.is_empty:
        x_poly, y_poly = kapali_poligon.exterior.xy
        ax.fill(x_poly, y_poly, alpha=0.2, color="royalblue", label="Kapalı Poligon")
        ax.plot(x_poly, y_poly, color="navy", linewidth=2)

    x_hat, y_hat = acik_hat.xy
    ax.plot(x_hat, y_hat, color="crimson", linestyle="--", linewidth=1.8, label="Açık Hat")

    gdf_nokta.plot(ax=ax, color="black", markersize=50, zorder=5)
    for _, row in gdf_nokta.iterrows():
        ax.annotate(
            row["etiket"],
            xy=(row.geometry.x, row.geometry.y),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
        )

    ax.set_title(f"Noktalar ({len(geometriler)} adet), Açık Hat ve Poligon (EPSG:32635)")
    ax.set_xlabel("Doğu (Easting, m)")
    ax.set_ylabel("Kuzey (Northing, m)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()

    out_path = proje_koku / "itu_poligon_analiz.png"
    plt.savefig(out_path, dpi=150)
    print("\nGörsel kaydedildi:", out_path)


if __name__ == "__main__":
    import pandas as pd

    main()