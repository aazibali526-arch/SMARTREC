from fastapi import APIRouter, Depends, HTTPException
from api.dependencies import get_recommender
from api.schemas import RecommendRequest, RecommendResponse

router = APIRouter()


@router.post("/recommend", response_model=RecommendResponse)
def recommend(payload: RecommendRequest, rec=Depends(get_recommender)):
    try:
        recs = rec.get_recommendations(
            payload.product_name,
            top_n=payload.top_n,
            same_category_only=payload.same_category_only,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"product": payload.product_name, "recommendations": recs}