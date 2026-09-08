# SmartRec — Intelligent Product Recommendation System
A machine learning web application that delivers real-time product recommendations using **content-based filtering**, **TF-IDF vectorization**, and **cosine similarity**. Built with FastAPI + Streamlit.

---

## Tech Stack
ML Engine: scikit-learn, pandas, numpy
Backend API: FastAPI, Uvicorn, Pydantic
Frontend UI: Streamlit
Model Storage: joblib / pickle
Testing: pytest, httpx
Deployment: Render / Railway

---

## Project Structure
```
smartrec/
├── data/
│   ├── raw_products.csv
│   └── clean_products.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_model_dev.ipynb
│   └── 03_evaluation.ipynb
├── ml/
│   ├── preprocess.py
│   ├── recommender.py
│   └── train.py
├── models/               # auto-generated, git-ignored
│   ├── tfidf_vectorizer.pkl
│   └── cosine_sim_matrix.pkl
├── api/
│   ├── main.py
│   ├── schemas.py
│   ├── dependencies.py
│   └── routes/
│       ├── search.py
│       └── recommend.py
├── frontend/
│   ├── app.py
│   ├── api_client.py
│   ├── components.py
│   └── style.css
├── tests/
│   ├── conftest.py
│   ├── test_recommender.py
│   └── test_api.py
├── requirements.txt
├── .env.example
├── .gitignore
├── Procfile
└── README.md
```

---

## Dataset
This project uses the **Amazon Products Sales Dataset 2023** from Kaggle.
**Download link:** https://www.kaggle.com/datasets/lokeshparab/amazon-products-dataset
After downloading, place the CSV file at:

data/raw_products.csv
```
Key columns used: `name`, `main_category`, `sub_category`, `ratings`, `no_of_ratings`, `discount_price`, `actual_price`

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/smartrec.git
cd smartrec
```

### 2. Create and activate virtual environment

```bash
# Create venv inside the project root
python -m venv venv

# Activate — Windows
venv\Scripts\activate

# Activate — Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

```bash
cp .env.example .env
```

Edit `.env` and set:
```
API_BASE_URL=http://localhost:8000
```

### 5. Download the dataset

Download from Kaggle (link above) and place it at `data/raw_products.csv`.

### 6. Train the model

```bash
python ml/train.py
```

This will generate `models/tfidf_vectorizer.pkl` and `models/cosine_sim_matrix.pkl`.

---

## Running the App

Open **two terminals**, both with the venv activated:

**Terminal 1 — FastAPI backend:**
```bash
uvicorn api.main:app --reload --port 8000
```

**Terminal 2 — Streamlit frontend:**
```bash
streamlit run frontend/app.py
```

Then open your browser at: **http://localhost:8501**

API docs (Swagger UI) available at: **http://localhost:8000/docs**

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health check |
| GET | `/search?q={query}` | Search products by keyword |
| POST | `/recommend` | Get top-N similar products |

### Example request

```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"product_name": "Apple iPhone 13", "top_n": 5}'
```

### Example response

```json
{
  "product": "Apple iPhone 13",
  "recommendations": [
    {"name": "Samsung Galaxy S21", "category": "Smartphones", "score": 0.87},
    {"name": "OnePlus 9 Pro", "category": "Smartphones", "score": 0.83}
  ]
}
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## How It Works

1. **Preprocessing** — Product `name`, `category`, and `description` are cleaned, lowercased, and combined into a single `combined_features` text field per product.
2. **TF-IDF Vectorization** — scikit-learn's `TfidfVectorizer` converts the text into numerical vectors, weighting terms by how unique they are across the dataset.
3. **Cosine Similarity** — A similarity matrix is computed between all product vectors. A score of 1.0 = identical, 0.0 = completely unrelated.
4. **Recommendation** — Given a product, the system looks up its row in the matrix, sorts by score descending, and returns the top-N results.
5. **API Layer** — FastAPI exposes the recommender as REST endpoints, loading the model once on startup.
6. **UI Layer** — Streamlit calls the API and renders results as interactive product cards.

---

## Team

| Name | Role |
|---|---|
| Aazib Ali (22526) | ML Engine + Training Pipeline |
| Partner Name | FastAPI Backend + Streamlit Frontend |

**Submitted to:** Mr. Hamza
**Department:** Computer Science
**Date:** 2026

---

## Future Enhancements

- Collaborative filtering using user interaction data
- Price-range filtering in recommendations
- Category-specific ranking
- User browsing history personalization
- Docker containerization for one-command deployment
