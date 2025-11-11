import pandas as pd


hourly = pd.read_csv("processed_data/final_route_hourly_population.csv")

# Build date dimension from GTFS calendar

calendar = pd.read_csv(r"Static data\calendar.txt")
start_date = pd.to_datetime(str(calendar["start_date"].iloc[0]), format="%Y%m%d")
end_date = pd.to_datetime(str(calendar["end_date"].iloc[0]), format="%Y%m%d")

dates = pd.date_range(start=start_date, end=end_date, freq="D")
date_dim = pd.DataFrame({"date": dates})
date_dim["day_of_week"] = date_dim["date"].dt.day_name()
date_dim["is_weekend"] = date_dim["day_of_week"].isin(["Saturday", "Sunday"]).astype(int)

# Add holidays
# Example holidays for Delhi (expand as needed)
holiday_dates = {
    "2021-01-26", "2021-04-02", "2021-04-25", "2021-05-14", "2021-05-26",
    "2021-07-21", "2021-08-15", "2021-08-19", "2021-08-30", "2021-10-02",
    "2021-10-15", "2021-10-19", "2021-10-20", "2021-11-04", "2021-12-25",
    "2022-01-26", "2022-03-01", "2022-03-18", "2022-04-10", "2022-04-14",
    "2022-04-15", "2022-05-03", "2022-05-16", "2022-07-10", "2022-08-09",
    "2022-08-15", "2022-08-19", "2022-08-31", "2022-10-02", "2022-10-05",
    "2022-10-08", "2022-10-24", "2022-12-25"
}
holiday_dates = set(pd.to_datetime(list(holiday_dates)))
date_dim["is_holiday"] = date_dim["date"].apply(lambda d: 1 if d in holiday_dates else 0)

# Expand route-hour to all dates
hourly["key"] = 1
date_dim["key"] = 1
expanded = hourly.merge(date_dim, on="key").drop("key", axis=1)

# Apply ridership adjustments
# Base factors
WEEKDAY_FACTOR = 1.0
WEEKEND_FACTOR = 0.8    # weekends slightly lower
HOLIDAY_FACTOR = 0.6    # holidays much lower

# Hourly profile (morning/evening peaks)
hour_profile = {
    6: 0.3, 7: 0.6, 8: 1.0, 9: 0.9, 10: 0.7, 11: 0.6, 12: 0.5,
    13: 0.5, 14: 0.6, 15: 0.8, 16: 0.9, 17: 1.0, 18: 0.9,
    19: 0.8, 20: 0.6, 21: 0.4, 22: 0.3
}

# Start with original ridership
expanded["expected_ridership_adj"] = expanded["expected_ridership"]

# Weekend adjustment
expanded.loc[expanded["is_weekend"] == 1, "expected_ridership_adj"] *= WEEKEND_FACTOR

# Holiday adjustment (applied on top of weekend if needed)
expanded.loc[expanded["is_holiday"] == 1, "expected_ridership_adj"] *= HOLIDAY_FACTOR

# Hourly scaling
expanded["expected_ridership_adj"] *= expanded["hour"].map(hour_profile).fillna(0.2)

# Round the adjusted ridership to nearest integer
expanded["expected_ridership_adj"] = expanded["expected_ridership_adj"].round().astype(int)


# ==============================
# Save final dataset
# ==============================
expanded.to_csv("processed_data/final_route_hourly_with_holidays_and_hourly_profiles.csv", index=False)

print("Final dataset with weekdays, weekends, holidays, and hourly profiles saved.")
