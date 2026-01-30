# Movie Recommendation System

A content-based movie recommendation system using TF-IDF and cosine similarity, with a Flask REST API.

## Project Structure

```
recommendation-movies/
├── pyproject.toml             # Project dependencies
├── README.md                  # This file
├── api/                       # Flask API application
│   ├── app.py                 # API server
│   └── recommender.py         # MovieRecommender class
├── training/                  # Model training
│   └── main.ipynb             # Jupyter notebook for training
├── data/
│   └── movies.csv             # Movie dataset
└── model/                     # Saved model files (generated)
    ├── tfidf_vectorizer.pkl   # Saved TF-IDF vectorizer
    ├── cosine_sim.pkl         # Saved cosine similarity matrix
    └── movies_df.pkl          # Saved processed dataframe
```

## Setup

1. **Install dependencies:**
   ```bash
   pip install -e .
   ```

2. **Train the model:**
   - Open `training/main.ipynb` in Jupyter/VS Code
   - Run all cells to process the data and save model components
   - This will generate the `.pkl` files in the `model/` directory

## Usage

### Running the Flask API

```bash
cd api
python app.py
```

The API will be available at `http://127.0.0.1:5000`

### API Endpoints

#### 1. Get Recommendations
```bash
POST /recommend
Content-Type: application/json

{
    "title": "The Dark Knight",
    "top_n": 10,
    "include_scores": false
}
```

Response:
```json
{
    "query": "The Dark Knight",
    "recommendations": [
        "Batman Begins",
        "The Dark Knight Rises",
        ...
    ],
    "count": 10
}
```

#### 2. Search Movies
```bash
GET /search?q=batman&limit=10
```

Response:
```json
{
    "query": "batman",
    "results": [
        "Batman Begins",
        "Batman Returns",
        ...
    ],
    "count": 10
}
```

#### 3. Get All Movies
```bash
GET /movies?limit=100&offset=0
```

#### 4. Get Statistics
```bash
GET /stats
```

#### 5. Health Check
```bash
GET /health
```

### Using the Model Directly

You can also use the `MovieRecommender` class directly in your Python code:

```pyapi.recommender import MovieRecommender

# Initialize the recommender
recommender = MovieRecommender(model_dir='../
recommender = MovieRecommender(model_dir='model')

# Get recommendations
recommendations = recommender.get_recommendations('The Dark Knight', top_n=10)
print(recommendations)

# Get recommendations with similarity scores
recommendations_with_scores = recommender.get_recommendations_with_scores('The Dark Knight', top_n=5)
print(recommendations_with_scores)

# Search for movies
search_results = recommender.search_movies('batman', limit=5)
print(search_results)
```

## Example cURL Commands

```bash
# Get recommendations (Windows PowerShell)
curl -X POST http://127.0.0.1:5000/recommend -H "Content-Type: application/json" -d '{\"title\": \"Nobody\", \"top_n\": 10}'

# Get recommendations (Linux/Mac)
curl -X POST http://127.0.0.1:5000/recommend \
  -H "Content-Type: application/json" \
  -d '{"title": "Nobody", "top_n": 10}'

# Search movies
curl "http://127.0.0.1:5000/search?q=nobody&limit=5"

# Health check
curl http://127.0.0.1:5000/health
```

## Development
training/
To retrain the model with new data:
1. Update `data/movies.csv`
2. Run all cells in `main.ipynb`
3. Restart the Flask API to load the new model

## Features

- ✅ Content-based filtering using TF-IDF and cosine similarity
- ✅ RESTful API with Flask
- ✅ Reusable model class
- ✅ Model persistence with joblib
- ✅ Movie search functionality
- ✅ Configurable number of recommendations
- ✅ Optional similarity scores
- ✅ CORS enabled for frontend integration
