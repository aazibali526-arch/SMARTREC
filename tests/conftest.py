import pytest
from ml.recommender import recommender


@pytest.fixture(scope="session", autouse=True)
def load_recommender():
    recommender.load()