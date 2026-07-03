import pandas as pd
from pathlib import Path

DATASET_PATH = Path(r"C:\Users\shadh\Downloads\Dataset .csv")
OUTPUT_PATH = Path(__file__).resolve().parent / "preprocessed_dataset.csv"


def preprocess(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path).copy()

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip().replace({"nan": None, "None": None, "": None})

    if "Restaurant ID" in df.columns:
        df = df.drop_duplicates(subset=["Restaurant ID"], keep="first")

    for col in ["Has Table booking", "Has Online delivery", "Is delivering now", "Switch to order menu"]:
        if col in df.columns:
            df[col] = df[col].replace({"Yes": 1, "No": 0, "yes": 1, "no": 0}).fillna(0).astype(int)

    for col in ["Restaurant ID", "Country Code", "Longitude", "Latitude", "Average Cost for two", "Price range", "Aggregate rating", "Votes"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())

    for col in ["Restaurant Name", "City", "Address", "Locality", "Locality Verbose", "Cuisines", "Currency", "Rating color", "Rating text"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    df.to_csv(OUTPUT_PATH, index=False)
    return df


data = preprocess(DATASET_PATH)

print("Total restaurants:", len(data))
print("Table booking count:", int((data["Has Table booking"] == 1).sum()))
print("Online delivery count:", int((data["Has Online delivery"] == 1).sum()))
print("Saved to:", OUTPUT_PATH)
