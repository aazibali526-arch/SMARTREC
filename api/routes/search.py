from fastapi import APIRouter, Depends, Query
from api.dependencies import get_recommender
from api.schemas import SearchResponse

router = APIRouter()


@router.get("/search", response_model=SearchResponse)
def search_products(q: str = Query(..., min_length=2), limit: int = 10, rec=Depends(get_recommender)):
    results = rec.search_products(q, limit=limit)
    return {"query": q, "results": results}