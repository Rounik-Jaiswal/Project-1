import pandas as pd

# Load static GTFS data
stops = pd.read_csv(r"Static data\stops.txt")
stop_times = pd.read_csv(r"Static data\stop_times.txt")
trips = pd.read_csv(r"Static data\trips.txt")
routes = pd.read_csv(r"Static data\routes.txt")

trip_stops = stop_times.merge(trips[["trip_id", "route_id"]], on="trip_id")

# Sort stops within each trip
trip_stops = trip_stops.sort_values(["trip_id", "stop_sequence"])

# Get first and last stop for each trip
trip_first_last = trip_stops.groupby("trip_id").agg(
    first_stop_id=("stop_id", "first"),
    last_stop_id=("stop_id", "last"),
    route_id=("route_id", "first")
).reset_index()

# Merge stop names
trip_first_last = trip_first_last.merge(stops[["stop_id", "stop_name"]], 
                                        left_on="first_stop_id", right_on="stop_id") \
                                 .rename(columns={"stop_name": "start_stop"})
trip_first_last = trip_first_last.merge(stops[["stop_id", "stop_name"]], 
                                        left_on="last_stop_id", right_on="stop_id") \
                                 .rename(columns={"stop_name": "end_stop"})

# For each route, pick one representative trip (first occurrence)
route_start_end = trip_first_last.groupby("route_id").first().reset_index()

# Merge with route info
route_start_end = route_start_end.merge(routes[["route_id", "route_short_name", "route_long_name"]], on="route_id")

# Save result
route_start_end[["route_id", "route_short_name", "route_long_name", "start_stop", "end_stop"]].to_csv(
    "processed_data/route_start_end.csv", index=False
)

print("Saved route_start_end.csv with start and end stops.")