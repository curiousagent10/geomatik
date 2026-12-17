import geopandas as gpd
from shapely.geometry import Point

# 3 noktanın koordinatlarını tanımlayın
coordinates = [(1, 2), (3, 4), (5, 6)]

# Noktaları saklamak için bir liste oluşturun
points = [Point(coord) for coord in coordinates]

# GeoDataFrame oluşturun
gdf = gpd.GeoDataFrame(geometry=points)

# GeoDataFrame'ı yazdırın
print(gdf)