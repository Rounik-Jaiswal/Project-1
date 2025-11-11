import geopandas as gpd
import pandas as pd

# Load GTFS data
stops = pd.read_csv(r"Static data\stops.txt")
stop_times = pd.read_csv(r"Static data\stop_times.txt")
trips = pd.read_csv(r"Static data\trips.txt")
routes = pd.read_csv(r"Static data\routes.txt")
fare_rules = pd.read_csv(r"Static data\fare_rules.txt")
fare_attributes = pd.read_csv(r"Static data\fare_attributes.txt")

# Convert stops to GeoDataFrame
stops_gdf = gpd.GeoDataFrame(
    stops,
    geometry=gpd.points_from_xy(stops.stop_lon, stops.stop_lat),
    crs="EPSG:4326"
)

# Load ward population data
wards_df = pd.read_csv("census dataset/wards_population.csv")

# Merge stops with ward population
stops_with_pop = stops_gdf.merge(
    wards_df,
    left_on="zone_id",   # adjust if needed
    right_on="wardcode", # adjust if needed
    how="left"
)

# Merge stop_times with stops (ward + population info)
stop_times_enriched = stop_times.merge(
    stops_with_pop[['stop_id','wardcode','total_population']],
    on="stop_id",
    how="left"
)

# Add route info
stop_times_enriched = stop_times_enriched.merge(
    trips[['trip_id','route_id']],
    on="trip_id",
    how="left"
)

#  Fix: avoid double counting
# Take unique ward per route, use max population (so not summed multiple times)
unique_route_wards = stop_times_enriched.groupby(['route_id','wardcode'])['total_population'].max().reset_index()

# Now aggregate demand per route
route_demand = unique_route_wards.groupby('route_id')['total_population'].sum().reset_index()

# Add route names
route_demand_named = route_demand.merge(
    routes[['route_id','route_short_name','route_long_name']],
    on="route_id",
    how="left"
)

print(route_demand_named.head())

route_demand_named.to_csv("census dataset/route_demand.csv", index=False)
