import pandas as pd

predicted_df = pd.read_csv("predicted_sample.csv")
routes_df = pd.read_csv("processed_data/route_start_end.csv")

merged_df = pd.merge(predicted_df, routes_df[['route_id', 'start_stop', 'end_stop']], on='route_id', how='left')

merged_df.to_csv("predicted_sample_with_stops.csv", index=False)

print("done")
