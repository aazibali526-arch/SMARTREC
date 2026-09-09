# SmartRec

A content-based product recommendation system. Given a product, SmartRec finds
and ranks similar products using **TF-IDF vectorization** and **cosine similarity**
over product name, category, and description — no user ratings or interaction
history required.

## Tech Stack

- **ML:** scikit-learn (TF-IDF + cosine similarity), Pandas, joblib
- **Backend:** FastAPI
- **Frontend:** Streamlit
- **Data:** Static CSV, no database

## Project Structure

```
SMARTREC/
├── ml/
│   ├── preprocess.py     # Cleans raw CSV → data/clean_products.csv
│   ├── recommender.py    # Recommender class (TF-IDF + cosine similarity)
│   └── train.py          # Fits TF-IDF, builds similarity matrix, saves models/
├── api/
│   ├── main.py           # FastAPI app entrypoint
│   ├── schemas.py        # Pydantic request/response models
│   ├── dependencies.py   # Shared recommender instance
│   └── routes/
│       ├── search.py     # GET /search
│       └── recommend.py  # POST /recommend
├── frontend/
│   ├── app.py             # Streamlit entrypoint
│   ├── api_client.py      # Calls to the FastAPI backend
│   └── components.py      # UI components (recommendation cards)
├── data/                  # raw_products.csv, clean_products.csv (not committed)
├── models/                # Trained artifacts (not committed)
└── requirements.txt
```

## Setup

### 1. Install dependencies

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

### 2. Get the dataset

Download the [Amazon Products Sales Dataset 2023](https://www.kaggle.com/datasets) (or any
similar product CSV) and place it at:

```
data/raw_products.csv
```

Required columns: `name, main_category, sub_category, image, link, ratings, no_of_ratings, discount_price, actual_price`

### 3. Preprocess and train

```bash
python -m ml.preprocess
python -m ml.train
```

This generates `data/clean_products.csv` and three model artifacts in `models/`:
`tfidf_vectorizer.pkl`, `cosine_sim_matrix.pkl`, `products_df.pkl`.

### 4. Run the backend

```bash
uvicorn api.main:app --reload --port 8000
```

API docs available at `http://localhost:8000/docs`.

### 5. Run the frontend

In a separate terminal:

```bash
cd frontend
streamlit run app.py
```

Opens at `http://localhost:8501`.

## API Endpoints

| Method | Endpoint      | Description                              |
|--------|---------------|-------------------------------------------|
| GET    | `/search`     | Search product names (`q`, `limit`)       |
| POST   | `/recommend`  | Get top-N similar products for a product  |
| GET    | `/`           | Health check + loaded product count       |

**POST /recommend** body:
```json
{
  "product_name": "exact or partial product name",
  "top_n": 5,
  "same_category_only": false
}
```

## How It Works

1. Product `name + main_category + sub_category` are combined into a single text field
2. `TfidfVectorizer` converts this into a TF-IDF matrix
3. `cosine_similarity` is computed once (at train time) across all products
4. At request time, the recommender looks up the product's row in the similarity
   matrix, sorts by score, and returns the top-N matches
5. Product lookup falls back to substring matching if an exact name match isn't found

## Notes

- No authentication, user accounts, or database — intentionally minimal scope
- `data/` and `models/` are gitignored; regenerate them locally via steps 2–3