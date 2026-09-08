# fit vectorizer, save .pkl files
"""
Loads clean_products.csv, fits TF-IDF vectorizer, computes cosine
similarity matrix, and saves both as .pkl files in models/.

Run ONCE before starting the FastAPI server:
    python ml/train.py
"""

import os
import logging
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ml.preprocess import preprocess, CLEAN_PATH

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────
MODELS_DIR        = "models"
VECTORIZER_PATH   = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
SIMILARITY_PATH   = os.path.join(MODELS_DIR, "cosine_sim_matrix.pkl")
PRODUCTS_PATH     = os.path.join(MODELS_DIR, "products_df.pkl")   # save clean df too


def train():
    """
    Full training pipeline:
    1. Load (or generate) clean data
    2. Fit TF-IDF vectorizer on combined_features
    3. Compute full cosine similarity matrix
    4. Save vectorizer + similarity matrix + products df to models/
    """

    # ── 1. Load clean data ────────────────────────────────────────────────────
    if not os.path.exists(CLEAN_PATH):
        log.info("clean_products.csv not found — running preprocess first ...")
        df = preprocess()
    else:
        log.info(f"Loading clean data from: {CLEAN_PATH}")
        df = pd.read_csv(CLEAN_PATH)

    log.info(f"Loaded {len(df)} products across {df['main_category'].nunique()} categories")

    # ── 2. Fit TF-IDF ─────────────────────────────────────────────────────────
    log.info("Fitting TF-IDF vectorizer ...")
    vectorizer = TfidfVectorizer(
        analyzer="word",         # tokenize by words
        ngram_range=(1, 2),      # unigrams + bigrams  e.g. "running shoes"
        max_features=10_000,     # top 10k terms — keeps matrix lean
        stop_words="english",    # remove 'the', 'and', 'of' etc.
        min_df=2,                # ignore terms appearing in < 2 products
        sublinear_tf=True,       # apply log normalization to TF
    )

    tfidf_matrix = vectorizer.fit_transform(df["combined_features"])
    log.info(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
    # shape → (n_products, n_features)  e.g. (10000, 10000)

    # ── 3. Compute cosine similarity ──────────────────────────────────────────
    log.info("Computing cosine similarity matrix (this may take a moment) ...")
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    log.info(f"Similarity matrix shape: {sim_matrix.shape}")
    # shape → (n_products, n_products)  e.g. (10000, 10000)

    # ── 4. Save artifacts ─────────────────────────────────────────────────────
    os.makedirs(MODELS_DIR, exist_ok=True)

    log.info(f"Saving vectorizer → {VECTORIZER_PATH}")
    joblib.dump(vectorizer, VECTORIZER_PATH)

    log.info(f"Saving similarity matrix → {SIMILARITY_PATH}")
    joblib.dump(sim_matrix, SIMILARITY_PATH)

    log.info(f"Saving products dataframe → {PRODUCTS_PATH}")
    joblib.dump(df.reset_index(drop=True), PRODUCTS_PATH)

    log.info("✅  Training complete! All artifacts saved to models/")

    # ── Quick sanity check ────────────────────────────────────────────────────
    sample_product = df["name"].iloc[0]
    idx = 0
    sim_scores = list(enumerate(sim_matrix[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:4]
    log.info(f"\nSanity check — Top 3 similar to: '{sample_product}'")
    for rank, (i, score) in enumerate(sim_scores, 1):
        log.info(f"  {rank}. {df['name'].iloc[i]}  (score: {score:.4f})")


if __name__ == "__main__":
    train()