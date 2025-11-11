import pandas as pd
import geopandas as gpd

# ==============================
# Load GTFS Static Data
# ==============================
stops = pd.read_csv(r"Static data\stops.txt")
stop_times = pd.read_csv(r"Static data\stop_times.txt")
trips = pd.read_csv(r"Static data\trips.txt")
routes = pd.read_csv(r"Static data\routes.txt")

# ==============================
# Load Ward Population Data
# ==============================
wards_df = pd.read_csv(r"census dataset\wards_population.csv")

# Merge stops with ward population
stops_with_pop = stops.merge(
    wards_df[['wardcode','standwardname','total_population']],
    left_on='zone_id',
    right_on='wardcode',
    how='left'
)

# Convert stops to GeoDataFrame
stops_gdf = gpd.GeoDataFrame(
    stops_with_pop,
    geometry=gpd.points_from_xy(stops_with_pop.stop_lon, stops_with_pop.stop_lat),
    crs="EPSG:4326"
)

# ==============================
# Merge stop_times with stops
# ==============================
stop_times_enriched = stop_times.merge(
    stops_gdf[['stop_id','wardcode','standwardname','total_population']],
    on='stop_id',
    how='left'
)

# Merge with trips to get route_id
stop_times_enriched = stop_times_enriched.merge(
    trips[['trip_id','route_id']],
    on='trip_id',
    how='left'
)

# Extract hour from arrival_time
stop_times_enriched['arrival_time'] = pd.to_datetime(stop_times_enriched['arrival_time'], errors='coerce')
stop_times_enriched['hour'] = stop_times_enriched['arrival_time'].dt.hour

# ==============================
# Remove overlapping wards per route
# ==============================
# Take the max population per ward per route to avoid double counting
unique_route_wards = stop_times_enriched.groupby(['route_id','wardcode']).agg(
    total_population=('total_population','max')
).reset_index()

# Route-level aggregation
route_demand = unique_route_wards.groupby('route_id').agg(
    route_total_population=('total_population','sum'),
    num_wards=('wardcode','nunique')
).reset_index()

# Count number of stops per route
num_stops = stop_times_enriched.groupby('route_id')['stop_id'].nunique().reset_index().rename(columns={'stop_id':'num_stops'})

# Merge route-level info
route_features = route_demand.merge(num_stops, on='route_id', how='left')
route_features = route_features.merge(routes[['route_id','route_short_name','route_long_name']], on='route_id', how='left')

# ==============================
# Generate realistic ridership
# ==============================
# Count trips per route
trips_per_route = trips.groupby('route_id')['trip_id'].nunique().reset_index().rename(columns={'trip_id':'num_trips'})
route_features = route_features.merge(trips_per_route, on='route_id', how='left')

# Realistic fraction (adjust based on actual ridership patterns)
RIDERSHIP_FRACTION = 0.005  # 0.5% of total population

# Expected ridership per route
route_features['expected_ridership'] = route_features['route_total_population'] * RIDERSHIP_FRACTION

# Expected ridership per trip
route_features['expected_ridership_per_trip'] = route_features['expected_ridership'] / route_features['num_trips']

# ==============================
# Hourly expected ridership
# ==============================
# Take unique ward per route per hour to avoid double counting
unique_hourly_route_wards = stop_times_enriched.groupby(['route_id','hour','wardcode']).agg(
    total_population=('total_population','max')
).reset_index()

# Aggregate per route per hour
hourly_population = unique_hourly_route_wards.groupby(['route_id','hour']).agg(
    route_hour_population=('total_population','sum')
).reset_index()

# Apply realistic fraction
hourly_population['expected_ridership'] = hourly_population['route_hour_population'] * RIDERSHIP_FRACTION

# ==============================
# Save final datasets
# ==============================
route_features.to_csv("processed_data/final_route_features.csv", index=False)
hourly_population.to_csv("processed_data/final_route_hourly_population.csv", index=False)

print("Final datasets saved with realistic ridership and no overlapping wards")
