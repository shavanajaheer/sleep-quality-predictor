import pandas as pd

# Read the dataset
df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")

print("First 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Fill missing values for Sleep Disorder
df["Sleep Disorder"] = df["Sleep Disorder"].fillna("No Disorder")

# Fill any remaining missing values in other columns
df = df.ffill()


# Save cleaned dataset
df.to_csv("cleaned_sleep_dataset.csv", index=False)

print("\nData Cleaning Completed Successfully!")