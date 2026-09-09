# TF-IDF + cosine similarity logic
"""
-----------------
Loads pre-trained TF-IDF artifacts and exposes a clean
get_recommendations() function used by the FastAPI routes.

This module has ZERO knowledge of FastAPI or Streamlit —
it is pure ML logic only.
"""

import os
import logging
import joblib
import pandas as pd
import numpy as np
from typing import List, Dict, Any

log = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────
MODELS_DIR      = "models"
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
SIMILARITY_PATH = os.path.join(MODELS_DIR, "cosine_sim_matrix.pkl")
PRODUCTS_PATH   = os.path.join(MODELS_DIR, "products_df.pkl")


# ─────────────────────────────────────────────────────────────────────────────
# Recommender class
# ─────────────────────────────────────────────────────────────────────────────

class Recommender:
    """
    Content-based product recommender using TF-IDF + cosine similarity.

    Usage
    -----
    rec = Recommender()
    rec.load()
    results = rec.get_recommendations("apple iphone 13", top_n=5)
    """

    def __init__(self):
        self.vectorizer  = None
        self.sim_matrix  = None
        self.products_df = None
        self._loaded     = False

    # ── Load ─────────────────────────────────────────────────────────────────

    def load(self) -> None:
        """
        Loads all three model artifacts from disk.
        Call this ONCE on application startup.
        Raises FileNotFoundError if train.py hasn't been run yet.
        """
        for path in [VECTORIZER_PATH, SIMILARITY_PATH, PRODUCTS_PATH]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Model artifact not found: {path}\n"
                    f"Please run:  python -m ml.train"
                )

        log.info("Loading model artifacts ...")
        self.vectorizer  = joblib.load(VECTORIZER_PATH)
        self.sim_matrix  = joblib.load(SIMILARITY_PATH)
        self.products_df = joblib.load(PRODUCTS_PATH)
        self._loaded     = True
        log.info(f"Recommender ready — {len(self.products_df)} products loaded")

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _check_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError("Recommender not loaded. Call .load() first.")

    def _find_product_index(self, product_name: str) -> int:
        """
        Finds the dataframe index of a product by name (case-insensitive).
        Falls back to a substring match if no exact match is found
        (handles minor copy-paste whitespace/character mismatches).
        Returns -1 if not found.
        """
        name_lower = product_name.lower().strip()

        matches = self.products_df[
            self.products_df["name"].str.lower() == name_lower
        ]
        if not matches.empty:
            return matches.index[0]

        # Fallback: substring match
        matches = self.products_df[
            self.products_df["name"].str.lower().str.contains(
                name_lower, regex=False, na=False
            )
        ]
        if not matches.empty:
            return matches.index[0]

        return -1

    def _row_to_dict(self, row: pd.Series, score: float) -> Dict[str, Any]:
        """Converts a dataframe row into a clean dictionary for the API."""
        return {
            "name"           : row["name"].title(),
            "main_category"  : row["main_category"].title(),
            "sub_category"   : row["sub_category"].title(),
            "rating"         : round(float(row["ratings"]), 1)
                               if pd.notna(row.get("ratings")) else None,
            "discount_price" : row.get("discount_price"),
            "actual_price"   : row.get("actual_price"),
            "similarity_score": round(float(score), 4),
        }

    # ── Public API ────────────────────────────────────────────────────────────

    def get_recommendations(
        self,
        product_name: str,
        top_n: int = 10,
        same_category_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Returns top-N similar products for a given product name.

        Parameters
        ----------
        product_name : str
            Name of the product to find recommendations for.
        top_n : int
            Number of recommendations to return (default 10).
        same_category_only : bool
            If True, only returns products from the same main_category.

        Returns
        -------
        List of dicts, each containing product info + similarity_score.

        Raises
        ------
        ValueError  — if product not found in the dataset.
        RuntimeError — if .load() was not called.
        """
        self._check_loaded()

        # Find the product
        idx = self._find_product_index(product_name)
        if idx == -1:
            raise ValueError(
                f"Product '{product_name}' not found. "
                f"Use /search to find valid product names."
            )

        # Get similarity scores for this product vs all others
        sim_scores = list(enumerate(self.sim_matrix[idx]))

        # Remove the product itself (score = 1.0 with itself)
        sim_scores = [(i, score) for i, score in sim_scores if i != idx]

        # Optional: filter to same category
        if same_category_only:
            product_category = self.products_df.iloc[idx]["main_category"]
            sim_scores = [
                (i, score) for i, score in sim_scores
                if self.products_df.iloc[i]["main_category"] == product_category
            ]

        # Sort by score descending
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        # Take top-N
        top_results = sim_scores[:top_n]

        # Build response list
        recommendations = []
        for i, score in top_results:
            row = self.products_df.iloc[i]
            recommendations.append(self._row_to_dict(row, score))

        return recommendations

    def search_products(self, query: str, limit: int = 10) -> List[str]:
        """
        Returns product names that contain the query string.
        Used by the /search endpoint for autocomplete.

        Parameters
        ----------
        query : str   — search keyword
        limit : int   — max results to return

        Returns
        -------
        List of matching product name strings.
        """
        self._check_loaded()

        if not query or len(query.strip()) < 2:
            return []

        query_lower = query.lower().strip()
        mask = self.products_df["name"].str.lower().str.contains(
            query_lower, regex=False, na=False
        )
        matches = self.products_df[mask]["name"].head(limit).tolist()
        # Return title-cased names
        return [name.title() for name in matches]

    def get_all_categories(self) -> List[str]:
        """Returns list of all unique main categories."""
        self._check_loaded()
        return sorted(self.products_df["main_category"].unique().tolist())

    def get_products_by_category(self, category: str, limit: int = 20) -> List[str]:
        """Returns product names from a specific category."""
        self._check_loaded()
        mask = self.products_df["main_category"].str.lower() == category.lower()
        return self.products_df[mask]["name"].head(limit).tolist()

    @property
    def total_products(self) -> int:
        self._check_loaded()
        return len(self.products_df)


# ─────────────────────────────────────────────────────────────────────────────
# Singleton instance — imported by FastAPI dependencies.py
# ─────────────────────────────────────────────────────────────────────────────

recommender = Recommender()


# ─────────────────────────────────────────────────────────────────────────────
# Quick test when run directly
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rec = Recommender()
    rec.load()

    print(f"\nTotal products: {rec.total_products}")
    print(f"Categories: {rec.get_all_categories()}")

    # Test search
    print("\n── Search: 'samsung' ──────────────────")
    results = rec.search_products("samsung", limit=5)
    for r in results:
        print(f"  {r}")

    # Test recommendations
    test_product = rec.products_df["name"].iloc[0]
    print(f"\n── Recommendations for: '{test_product.title()}' ──")
    recs = rec.get_recommendations(test_product, top_n=5)
    for i, r in enumerate(recs, 1):
        print(f"  {i}. {r['name']}  [{r['main_category']}]  score={r['similarity_score']}")