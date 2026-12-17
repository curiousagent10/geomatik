from pathlib import Path
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point, Polygon


def aciklik_acisi_derece(p1: Point, p2: Point) -> float:
    dx = p2.x - p1.x
    dy = p2.y - p1.y
    aci = np.degrees(np.arctan2(dx, dy))
    return float(aci % 360.0)


def mesafe_metre(p1: Point, p2: Point) -> float:
    return float(p1.distance(p2))


def poligon_ic_acilari(poly: Polygon) -> list[float]:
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


def acisal_sirala(noktalar: list[tuple[str, Point]]) -> list[tuple[str, Point]]:
    cx = np.mean([p.x for _, p in noktalar])
    cy = np.mean([p.y for _, p in noktalar])
    return sorted(noktalar, key=lambda item: np.arctan2(item[1].y - cy, item[1].x - cx))


def noktalari_yukle(geojson_yolu: Path) -> gpd.GeoDataFrame:
    if not geojson_yolu.exists():
        raise FileNotFoundError(f"GeoJSON bulunamadı: {geojson_yolu}")

    gdf = gpd.read_file(geojson_yolu)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")

    gdf = gdf.explode(index_parts=False).reset_index(drop=True)

    kayitlar = []
    sayac = 1
    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue

        ad_adayi = next(
            (str(row[c]).strip() for c in ["ad", "name", "title", "id"] if c in gdf.columns and pd.notna(row[c]) and str(row[c]).strip()),
            None,
        )

        if geom.geom_type == "Point":
            kayitlar.append({"etiket": ad_adayi or f"N{sayac}", "geometry": geom})
            sayac += 1
        elif geom.geom_type == "LineString":
            for i, coord in enumerate(geom.coords, start=1):
                kayitlar.append({"etiket": f"{ad_adayi or 'H'}_K{i}", "geometry": Point(coord)})
                sayac += 1
        elif geom.geom_type == "Polygon":
            for i, coord in enumerate(list(geom.exterior.coords)[:-1], start=1):
                kayitlar.append({"etiket": f"{ad_adayi or 'P'}_K{i}", "geometry": Point(coord)})
                sayac += 1

    if len(kayitlar) < 3:
        raise ValueError(f"Poligon ve açı hesabı için en az 3 nokta gerekli, bulunan: {len(kayitlar)}")

    gdf_nokta = gpd.GeoDataFrame(kayitlar, crs=gdf.crs)
    return gdf_nokta.to_crs("EPSG:32635")


def sinir_yukle(sinir_yolu: Path) -> gpd.GeoDataFrame | None:
    if not sinir_yolu.exists():
        return None
    gdf_sinir = gpd.read_file(sinir_yolu)
    if gdf_sinir.crs is None:
        gdf_sinir = gdf_sinir.set_crs("EPSG:4326")
    return gdf_sinir.to_crs("EPSG:32635")


def main() -> None:
    proje_koku = Path(__file__).resolve().parent.parent
    geojson_yolu = proje_koku / "data" / "secilen_noktalar.geojson"
    sinir_yolu = proje_koku / "data" / "itu_sinir.geojson"

    gdf_nokta = noktalari_yukle(geojson_yolu)
    gdf_sinir = sinir_yukle(sinir_yolu)

    if gdf_sinir is not None and not gdf_sinir.empty:
        sinir_geom = gdf_sinir.union_all()
        gdf_nokta["sinir_icinde"] = gdf_nokta.geometry.within(sinir_geom)
        print(
            f"İTÜ Sınır Kontrolü: {gdf_nokta['sinir_icinde'].sum()}/{len(gdf_nokta)} nokta sınır içinde."
        )

    ham_liste = list(zip(gdf_nokta["etiket"], gdf_nokta.geometry))
    acik_hat = LineString([p for _, p in ham_liste])
    kapali_poligon = Polygon([p for _, p in ham_liste])

    if not kapali_poligon.is_valid:
        sirali_liste = acisal_sirala(ham_liste)
        kapali_poligon = Polygon([p for _, p in sirali_liste])
        sirali_mod = "Açısal Sıralı"
    else:
        sirali_liste = ham_liste
        sirali_mod = "Seçim Sırası"

    print(f"Toplam {len(ham_liste)} nokta yüklendi (EPSG:32635) | Poligon modu: {sirali_mod}")
    for ad, pt in sirali_liste:
        print(f"  {ad}: E={pt.x:.2f} m, N={pt.y:.2f} m")

    print("\n--- Kenar Mesafeleri ve Açıklık Açıları (Açık Hat Sırası) ---")
    for (a, p1), (b, p2) in zip(ham_liste[:-1], ham_liste[1:]):
        d = mesafe_metre(p1, p2)
        az = aciklik_acisi_derece(p1, p2)
        print(f"{a} -> {b} | Mesafe: {d:.2f} m | Açıklık Açısı: {az:.2f}°")

    print("\n--- Kapalı Poligon Özellikleri ---")
    print(f"Geçerli Poligon mu?: {kapali_poligon.is_valid}")
    print(f"Alan: {kapali_poligon.area:.2f} m²")
    print(f"Çevre: {kapali_poligon.length:.2f} m")
    print(f"İç Açılar ({len(sirali_liste)} köşe): {poligon_ic_acilari(kapali_poligon)}")

    bagli_poligonlar: list[Polygon] = []
    if len(sirali_liste) >= 4 and kapali_poligon.is_valid:
        pts_s = [p for _, p in sirali_liste]
        mid = len(pts_s) // 2
        poly_a = Polygon(pts_s[: mid + 1])
        poly_b = Polygon([pts_s[0], pts_s[mid]] + pts_s[mid + 1 :])
        if poly_a.is_valid and poly_b.is_valid:
            bagli_poligonlar = [poly_a, poly_b]
            ortak_kenar = poly_a.intersection(poly_b).length
            print("\n--- Bağlı Poligon Özeti (Ortak Kenarlı İki Bölge) ---")
            print(f"Bölge 1 Alan: {poly_a.area:.2f} m² | Bölge 2 Alan: {poly_b.area:.2f} m²")
            print(f"Ortak Kenar Uzunluğu: {ortak_kenar:.2f} m | Komşu mu?: {poly_a.touches(poly_b)}")

    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    if gdf_sinir is not None and not gdf_sinir.empty:
        gdf_sinir.boundary.plot(ax=ax, color="darkgreen", linewidth=2, linestyle="-.", label="İTÜ Sınırı")

    if kapali_poligon.is_valid and not kapali_poligon.is_empty:
        x_poly, y_poly = kapali_poligon.exterior.xy
        ax.fill(x_poly, y_poly, alpha=0.18, color="royalblue", label="Kapalı Poligon")
        ax.plot(x_poly, y_poly, color="navy", linewidth=2)

    if bagli_poligonlar:
        renkler = ["#2b8cbe", "#7bccc4"]
        for idx, bp in enumerate(bagli_poligonlar, start=1):
            bx, by = bp.exterior.xy
            ax.fill(bx, by, alpha=0.22, color=renkler[(idx - 1) % len(renkler)], label=f"Bağlı Poligon {idx}")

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

    ax.set_title(f"Noktalar ({len(ham_liste)} adet) — {sirali_mod} (EPSG:32635)")
    ax.set_xlabel("Doğu (Easting, m)")
    ax.set_ylabel("Kuzey (Northing, m)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()

    out_path = proje_koku / "itu_poligon_analiz.png"
    plt.savefig(out_path, dpi=150)
    print("\nGörsel kaydedildi:", out_path)


if __name__ == "__main__":
    main()