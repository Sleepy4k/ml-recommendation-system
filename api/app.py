from flask import Flask, jsonify, request
from flask_cors import CORS

from recommender import MovieRecommender

app = Flask(__name__)
CORS(app)

try:
    recommender = MovieRecommender(model_dir="../model")
except FileNotFoundError as e:
    print(f"Error: {e}")
    print("Please run the notebook first to train and save the model.")
    recommender = None


@app.route("/")
def home():
    return jsonify(
        {
            "name": "Movie Recommendation API",
            "version": "1.0.0",
            "endpoints": {
                "GET /": "API documentation",
                "GET /health": "Health check",
                "POST /recommend": "Get movie recommendations",
                "GET /search": "Search for movies",
                "GET /movies": "Get all movies",
                "GET /stats": "Get dataset statistics",
            },
        }
    )


@app.route("/health")
def health():
    if recommender is None:
        return jsonify({"status": "unhealthy", "message": "Model not loaded"}), 503

    return jsonify(
        {
            "status": "healthy",
            "model_loaded": True,
            "movie_count": recommender.get_movie_count(),
        }
    )


@app.route("/recommend", methods=["POST"])
def recommend():
    if recommender is None:
        return jsonify(
            {"error": "Model not loaded. Please train the model first."}
        ), 503

    data = request.get_json()

    if not data or "title" not in data:
        return jsonify({"error": "Missing required field: title"}), 400

    title = data["title"]
    top_n = data.get("top_n", 10)
    include_scores = data.get("include_scores", False)

    # Validate top_n
    if not isinstance(top_n, int) or top_n < 1 or top_n > 50:
        return jsonify({"error": "top_n must be an integer between 1 and 50"}), 400

    # Get recommendations
    if include_scores:
        recommendations = recommender.get_recommendations_with_scores(title, top_n)
    else:
        recommendations = recommender.get_recommendations(title, top_n)

    # Check if movie was not found
    if isinstance(recommendations, str):
        return jsonify({"error": recommendations}), 404

    return jsonify(
        {
            "query": title,
            "recommendations": recommendations,
            "count": len(recommendations),
        }
    )


@app.route("/search", methods=["GET"])
def search():
    if recommender is None:
        return jsonify(
            {"error": "Model not loaded. Please train the model first."}
        ), 503

    query = request.args.get("q", "")
    limit = request.args.get("limit", 10, type=int)

    if not query:
        return jsonify({"error": "Missing required parameter: q"}), 400

    if limit < 1 or limit > 100:
        return jsonify({"error": "limit must be between 1 and 100"}), 400

    results = recommender.search_movies(query, limit)

    return jsonify({"query": query, "results": results, "count": len(results)})


@app.route("/movies", methods=["GET"])
def get_movies():
    if recommender is None:
        return jsonify(
            {"error": "Model not loaded. Please train the model first."}
        ), 503

    limit = request.args.get("limit", type=int)
    offset = request.args.get("offset", 0, type=int)

    all_movies = recommender.get_all_movies()

    # Apply pagination
    if limit:
        movies = all_movies[offset : offset + limit]
    else:
        movies = all_movies[offset:]

    return jsonify(
        {
            "movies": movies,
            "count": len(movies),
            "total": len(all_movies),
            "offset": offset,
        }
    )


@app.route("/stats", methods=["GET"])
def stats():
    if recommender is None:
        return jsonify(
            {"error": "Model not loaded. Please train the model first."}
        ), 503

    return jsonify({"total_movies": recommender.get_movie_count()})


@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    if recommender is None:
        print("\nWARNING: Model not loaded!")
        print(
            "Please run the notebook (main.ipynb) first to train and save the model.\n"
        )
    else:
        print("\nMovie Recommendation API started!")
        print(f"Loaded {recommender.get_movie_count()} movies")
        print("API available at: http://127.0.0.1:35436\n")

    app.run(debug=True, host="0.0.0.0", port=35436)
