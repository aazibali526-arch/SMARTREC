from pydantic import BaseModel, Field
from typing import Optional, List


class RecommendRequest(BaseModel):
    product_name: str = Field(..., min_length=1, description="Exact or close product name")
    top_n: int = Field(default=5, ge=1, le=50)
    same_category_only: bool = False


class RecommendationItem(BaseModel):
    name: str
    main_category: str
    sub_category: str
    rating: Optional[float] = None
    discount_price: Optional[float] = None
    actual_price: Optional[float] = None
    similarity_score: float


class RecommendResponse(BaseModel):
    product: str
    recommendations: List[RecommendationItem]


class SearchResponse(BaseModel):
    query: str
    results: List[str]