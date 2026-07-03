import pandas as pd
import numpy as np
from pathlib import Path


DATASET_PATH = Path(r"C:\Users\shadh\Downloads\Dataset .csv")
OUTPUT_PATH = Path(__file__).resolve().parent / "preprocessed_dataset.csv"


def preprocess_dataset(path: Path) -> pd.DataFrame:
    """Load the restaurant dataset, clean missing values, and prepare it for analysis."""
    df = pd.read_csv(path)
    original_shape = df.shape

    df = df.copy()

    # Standardize text columns and handle empty values
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].replace({"nan": np.nan, "None": np.nan, "": np.nan})

    # Remove duplicate restaurants if a unique identifier exists
    if "Restaurant ID" in df.columns:
        df = df.drop_duplicates(subset=["Restaurant ID"], keep="first")

    # Convert yes/no columns to numeric flags
    yes_no_columns = ["Has Table booking", "Has Online delivery", "Is delivering now", "Switch to order menu"]
    for col in yes_no_columns:
        if col in df.columns:
            df[col] = df[col].replace({"Yes": 1, "No": 0, "yes": 1, "no": 0, "Y": 1, "N": 0})
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(0).astype(int)

    # Convert numeric columns to numeric types and fill missing values
    numeric_columns = [
        "Restaurant ID",
        "Country Code",
        "Longitude",
        "Latitude",
        "Average Cost for two",
        "Price range",
        "Aggregate rating",
        "Votes",
    ]
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].median())

    # Fill missing categorical values with a placeholder
    categorical_columns = [
        "Restaurant Name",
        "City",
        "Address",
        "Locality",
        "Locality Verbose",
        "Cuisines",
        "Currency",
        "Rating color",
        "Rating text",
    ]
    for col in categorical_columns:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    # Create additional engineered features
    if "Restaurant Name" in df.columns:
        df["Restaurant Name Length"] = df["Restaurant Name"].astype(str).str.len()

    if "Address" in df.columns:
        df["Address Length"] = df["Address"].astype(str).str.len()

    if "Cuisines" in df.columns:
        df["Cuisine Count"] = df["Cuisines"].astype(str).str.split(",").str.len()

    if "Has Table booking" in df.columns:
        df["Has Table Booking"] = df["Has Table booking"].astype(str).str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0}).fillna(0).astype(int)

    if "Has Online delivery" in df.columns:
        df["Has Online Delivery"] = df["Has Online delivery"].astype(str).str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0}).fillna(0).astype(int)

    # Ensure price range is integer and ratings remain numeric
    if "Price range" in df.columns:
        df["Price range"] = df["Price range"].fillna(0).astype(int)

    df.to_csv(OUTPUT_PATH, index=False)

    return df


data = preprocess_dataset(DATASET_PATH)

print("\nRESTAURANT TABLE BOOKING AND ONLINE DELIVERY ANALYSIS")
print("=" * 80)

# ============================================================================
# 1. PERCENTAGE OF RESTAURANTS WITH TABLE BOOKING AND ONLINE DELIVERY
# ============================================================================
print("\n1. PERCENTAGE ANALYSIS")
print("-" * 80)

total_restaurants = len(data)

# Table booking
table_booking_count = (data["Has Table booking"] == 1).sum()
table_booking_pct = (table_booking_count / total_restaurants) * 100

print(f"Total restaurants: {total_restaurants}")
print(f"\nTable Booking:")
print(f"  - Restaurants with table booking: {table_booking_count}")
print(f"  - Percentage: {table_booking_pct:.2f}%")

# Online delivery
online_delivery_count = (data["Has Online delivery"] == 1).sum()
online_delivery_pct = (online_delivery_count / total_restaurants) * 100

print(f"\nOnline Delivery:")
print(f"  - Restaurants with online delivery: {online_delivery_count}")
print(f"  - Percentage: {online_delivery_pct:.2f}%")

# Both services
both_services = ((data["Has Table booking"] == 1) &
                 (data["Has Online delivery"] == 1)).sum()
both_pct = (both_services / total_restaurants) * 100

print(f"\nBoth Services:")
print(f"  - Restaurants with both services: {both_services}")
print(f"  - Percentage: {both_pct:.2f}%")

# ============================================================================
# 2. COMPARE AVERAGE RATINGS: WITH/WITHOUT TABLE BOOKING
# ============================================================================
print("\n\n2. AVERAGE RATINGS COMPARISON - TABLE BOOKING")
print("-" * 80)

# Filter data
with_booking = data[data["Has Table booking"] == 1]
without_booking = data[data["Has Table booking"] == 0]

avg_rating_with_booking = with_booking["Aggregate rating"].mean()
avg_rating_without_booking = without_booking["Aggregate rating"].mean()
rating_difference = avg_rating_with_booking - avg_rating_without_booking

print("Restaurants WITH table booking:")
print(f"  - Count: {len(with_booking)}")
print(f"  - Average rating: {avg_rating_with_booking:.2f}")
print(f"  - Median rating: {with_booking['Aggregate rating'].median():.2f}")
print(f"  - Std deviation: {with_booking['Aggregate rating'].std():.2f}")

print(f"\nRestaurants WITHOUT table booking:")
print(f"  - Count: {len(without_booking)}")
print(f"  - Average rating: {avg_rating_without_booking:.2f}")
print(f"  - Median rating: {without_booking['Aggregate rating'].median():.2f}")
print(f"  - Std deviation: {without_booking['Aggregate rating'].std():.2f}")

print(f"\nDifference (With - Without): {rating_difference:.2f}")
if rating_difference > 0:
    print(f"  → Restaurants WITH table booking have {rating_difference:.2f} HIGHER average rating")
else:
    print(f"  → Restaurants WITHOUT table booking have {abs(rating_difference):.2f} HIGHER average rating")

# ============================================================================
# 3. ONLINE DELIVERY AVAILABILITY BY PRICE RANGE
# ============================================================================
print("\n\n3. ONLINE DELIVERY ANALYSIS BY PRICE RANGE")
print("-" * 80)

price_range_analysis = data.groupby("Price range").agg({
    "Restaurant ID": "count",
    "Has Online delivery": lambda x: (x == 1).sum(),
    "Aggregate rating": "mean"
}).round(2)

price_range_analysis.columns = ["Total Restaurants", "With Online Delivery", "Avg Rating"]
price_range_analysis["Online Delivery %"] = (
    (price_range_analysis["With Online Delivery"] / price_range_analysis["Total Restaurants"] * 100)
).round(2)

price_range_analysis = price_range_analysis[["Total Restaurants", "With Online Delivery",
                                             "Online Delivery %", "Avg Rating"]]

print("\nDetailed breakdown by price range:\n")
print(price_range_analysis.to_string())

print("\n\nSummary by Price Range:")
for price_range in sorted(data["Price range"].unique()):
    price_data = data[data["Price range"] == price_range]
    online_delivery_yes = (price_data["Has Online delivery"] == 1).sum()
    total = len(price_data)
    percentage = (online_delivery_yes / total) * 100
    avg_rating = price_data["Aggregate rating"].mean()

    price_label = f"Rs. " * price_range if price_range > 0 else "Not specified"
    print(f"\nPrice Range {price_range}: {price_label}")
    print(f"  - Total restaurants: {total}")
    print(f"  - Online delivery available: {online_delivery_yes} ({percentage:.2f}%)")
    print(f"  - Average rating: {avg_rating:.2f}")

# ============================================================================
# 4. MOST COMMON PRICE RANGE AND RATING COLOR SUMMARY
# ============================================================================
print("\n\n4. PRICE RANGE AND RATING COLOR SUMMARY")
print("-" * 80)

price_counts = data["Price range"].value_counts()
most_common_price_range = price_counts.idxmax()

price_rating_summary = (
    data.groupby(["Price range", "Rating color"])["Aggregate rating"]
    .mean()
    .reset_index()
)

print(f"Most common price range: {most_common_price_range}")
print("\nAverage rating by price range and rating color:")
print(price_rating_summary.to_string(index=False))

highest_avg_rating_row = price_rating_summary.sort_values("Aggregate rating", ascending=False).head(1)
if not highest_avg_rating_row.empty:
    best_price_range = int(highest_avg_rating_row.iloc[0]["Price range"])
    best_color = highest_avg_rating_row.iloc[0]["Rating color"]
    best_avg_rating = highest_avg_rating_row.iloc[0]["Aggregate rating"]
    print(f"\nHighest average rating: {best_avg_rating:.2f} -> Price range {best_price_range}, Rating color: {best_color}")

print("\n" + "=" * 80)