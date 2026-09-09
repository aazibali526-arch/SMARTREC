from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from ml.recommender import recommender
from api.routes import search, recommend


@asynccontextmanager
async def lifespan(app: FastAPI):
    recommender.load()
    yield


app = FastAPI(title="SmartRec API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(search.router)
app.include_router(recommend.router)


@app.get("/")
def health():
    return {"status": "ok", "products_loaded": recommender.total_products}