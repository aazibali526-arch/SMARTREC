# clean, normalize, combine features
"""
Loads raw Amazon product CSV, cleans it, engineers features,
and saves a balanced clean dataset ready for TF-IDF training.
"""

import os
import re
import logging
import pandas as pd

# ── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────
RAW_PATH   = os.path.join("data", "raw_products.csv")
CLEAN_PATH = os.path.join("data", "clean_products.csv")

# Rows to keep per main_category (keeps dataset balanced & manageable)
SAMPLES_PER_CATEGORY = 500   # 500 × 20 categories ≈ 10,000 rows total


# ─────────────────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────────────────

def clean_price(price_str: str) -> float:
    """
    Converts '₹32,999' → 32999.0
    Returns NaN if conversion fails.
    """
    if pd.isna(price_str):
        return float("nan")
    # Remove rupee symbol, commas, spaces
    cleaned = re.sub(r"[₹,\s]", "", str(price_str))
    try:
        return float(cleaned)
    except ValueError:
        return float("nan")


def clean_rating(rating_str: str) -> float:
    """
    Converts '4.2' → 4.2
    Rejects junk values like 'Get', 'FREE', '₹99'
    Returns NaN if not a valid rating (0.0 – 5.0).
    """
    if pd.isna(rating_str):
        return float("nan")
    try:
        val = float(str(rating_str).strip())
        return val if 0.0 <= val <= 5.0 else float("nan")
    except ValueError:
        return float("nan")


def clean_no_of_ratings(val: str) -> float:
    """
    Converts '2,255' → 2255.0
    """
    if pd.isna(val):
        return float("nan")
    cleaned = re.sub(r"[,\s]", "", str(val))
    try:
        return float(cleaned)
    except ValueError:
        return float("nan")


def normalize_text(text: str) -> str:
    """
    Lowercases and strips extra whitespace from a string.
    """
    if pd.isna(text):
        return ""
    return re.sub(r"\s+", " ", str(text).lower().strip())


def build_combined_features(row: pd.Series) -> str:
    """
    Combines name + main_category + sub_category into a single
    text string that TF-IDF will vectorize.

    Repeating main_category twice gives it slightly more weight
    in the similarity calculation — a simple but effective trick.
    """
    return (
        f"{row['name']} "
        f"{row['main_category']} {row['main_category']} "
        f"{row['sub_category']}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main preprocessing pipeline
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(
    raw_path: str = RAW_PATH,
    clean_path: str = CLEAN_PATH,
    samples_per_category: int = SAMPLES_PER_CATEGORY,
) -> pd.DataFrame:
    """
    Full preprocessing pipeline.

    Steps
    -----
    1. Load raw CSV
    2. Drop useless columns
    3. Clean & type-cast all columns
    4. Drop rows missing critical fields
    5. Remove duplicates
    6. Normalize text
    7. Build combined_features for TF-IDF
    8. Balanced sampling across categories
    9. Save to clean_path

    Returns
    -------
    pd.DataFrame  — the cleaned, sampled dataframe
    """

    # ── 1. Load ──────────────────────────────────────────────────────────────
    log.info(f"Loading raw data from: {raw_path}")
    df = pd.read_csv(raw_path, index_col=0)   # index_col=0 drops 'Unnamed: 0'
    log.info(f"Raw shape: {df.shape}")

    # ── 2. Drop useless columns ───────────────────────────────────────────────
    df.drop(columns=["image", "link"], inplace=True)
    log.info("Dropped: image, link")

    # ── 3. Clean & type-cast columns ─────────────────────────────────────────
    log.info("Cleaning columns ...")

    df["ratings"]       = df["ratings"].apply(clean_rating)
    df["no_of_ratings"] = df["no_of_ratings"].apply(clean_no_of_ratings)
    df["discount_price"] = df["discount_price"].apply(clean_price)
    df["actual_price"]   = df["actual_price"].apply(clean_price)

    # ── 4. Drop rows missing critical fields ─────────────────────────────────
    critical = ["name", "main_category", "sub_category"]
    before = len(df)
    df.dropna(subset=critical, inplace=True)
    log.info(f"Dropped {before - len(df)} rows missing critical fields → {len(df)} rows")

    # ── 5. Remove duplicates on product name ─────────────────────────────────
    before = len(df)
    df.drop_duplicates(subset=["name"], keep="first", inplace=True)
    log.info(f"Dropped {before - len(df)} duplicate names → {len(df)} rows")

    # ── 6. Normalize text columns ─────────────────────────────────────────────
    df["name"]          = df["name"].apply(normalize_text)
    df["main_category"] = df["main_category"].apply(normalize_text)
    df["sub_category"]  = df["sub_category"].apply(normalize_text)

    # Drop empty names that survived normalization
    df = df[df["name"].str.len() > 0].reset_index(drop=True)

    # ── 7. Build combined_features ────────────────────────────────────────────
    log.info("Building combined_features column ...")
    df["combined_features"] = df.apply(build_combined_features, axis=1)

    # ── 8. Balanced sampling ──────────────────────────────────────────────────
    log.info(
        f"Sampling up to {samples_per_category} rows per category ..."
    )
    sampled_frames = []
    for category, grp in df.groupby("main_category"):
        sampled_frames.append(
            grp.sample(n=min(len(grp), samples_per_category), random_state=42)
        )
    df = pd.concat(sampled_frames).reset_index(drop=True)
    log.info(f"Final shape after sampling: {df.shape}")
    log.info(f"Categories: {df['main_category'].nunique()}")

    # ── 9. Save ───────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(clean_path), exist_ok=True)
    df.to_csv(clean_path, index=False)
    log.info(f"Clean data saved to: {clean_path}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Run directly
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = preprocess()
    print("\n── Sample output ──────────────────────────────")
    print(df[["name", "main_category", "sub_category", "combined_features"]].head(5).to_string())
    print(f"\nTotal products: {len(df)}")
    print(f"Categories:\n{df['main_category'].value_counts()}")