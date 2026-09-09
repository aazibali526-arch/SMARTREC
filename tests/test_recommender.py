from ml.recommender import recommender


def test_recommender_loaded():
    assert recommender.total_products > 0


def test_search_returns_results():
    results = recommender.search_products("samsung", limit=5)
    assert isinstance(results, list)
    assert len(results) <= 5


def test_search_empty_query_returns_empty():
    assert recommender.search_products("a", limit=5) == []


def test_get_recommendations_returns_top_n():
    sample_name = recommender.products_df["name"].iloc[0]
    recs = recommender.get_recommendations(sample_name, top_n=3)
    assert len(recs) <= 3
    for r in recs:
        assert "similarity_score" in r


def test_get_recommendations_invalid_product_raises():
    import pytest
    with pytest.raises(ValueError):
        recommender.get_recommendations("this product definitely does not exist xyz123", top_n=5)