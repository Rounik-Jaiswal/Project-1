import pandas as pd

# Load shapefile attribute CSV
wards_df = pd.read_csv("census dataset\Delhi_Ward_Boundary_2022.csv")

# Load Kaggle population CSV
pop_df = pd.read_csv("census dataset\SEC_WW_POP_2022.csv")


# Convert to uppercase and strip spaces for consistency
wards_df['standwardname'] = wards_df['standwardname'].str.upper().str.strip()
pop_df['ward'] = pop_df['ward'].str.upper().str.strip()

# Merging the data set based on ward name 
merged_df = wards_df.merge(pop_df, left_on="standwardname", right_on="ward", how="left")

print(merged_df[['wardcode','standwardname','total_pop','total_population']].head())


merged_df.to_csv("census dataset\wards_population.csv", index=False)
