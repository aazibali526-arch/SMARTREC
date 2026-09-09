from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_search_endpoint():
    response = client.get("/search", params={"q": "samsung", "limit": 5})
    assert response.status_code == 200
    assert "results" in response.json()


def test_recommend_endpoint_not_found():
    response = client.post("/recommend", json={"product_name": "nonexistent xyz product 999", "top_n": 5})
    assert response.status_code == 404