import os
from typing import List, Union

import joblib


class MovieRecommender:
    def __init__(self, model_dir: str = "model"):
        self.model_dir = model_dir
        self.tfidf = None
        self.cosine_sim = None
        self.df = None
        self._load_model()

    def _load_model(self):
        """Load all model components from disk."""
        try:
            self.tfidf = joblib.load(
                os.path.join(self.model_dir, "tfidf_vectorizer.pkl")
            )
            self.cosine_sim = joblib.load(
                os.path.join(self.model_dir, "cosine_sim.pkl")
            )
            self.df = joblib.load(os.path.join(self.model_dir, "movies_df.pkl"))
            print(f"Model loaded successfully from {self.model_dir}")
            print(f"Dataset contains {len(self.df)} movies")
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"Model files not found in {self.model_dir}. "
                "Please train the model first by running the notebook."
            ) from e

    def get_recommendations(self, title: str, top_n: int = 10) -> Union[List[str], str]:
        try:
            # Find the index of the movie
            idx = self.df[self.df["title"] == title].index[0]

            # Get similarity scores for all movies with this movie
            sim_scores = list(enumerate(self.cosine_sim[idx]))

            # Sort movies based on similarity scores
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

            # Get top N similar movies (excluding the movie itself)
            sim_scores = sim_scores[1 : top_n + 1]

            # Get movie indices
            movie_indices = [i[0] for i in sim_scores]

            # Return movie titles
            return self.df["title"].iloc[movie_indices].tolist()

        except IndexError:
            return f"Movie titled '{title}' not found in the dataset."

    def get_recommendations_with_scores(
        self, title: str, top_n: int = 10
    ) -> Union[List[dict], str]:
        try:
            # Find the index of the movie
            idx = self.df[self.df["title"] == title].index[0]

            # Get similarity scores for all movies with this movie
            sim_scores = list(enumerate(self.cosine_sim[idx]))

            # Sort movies based on similarity scores
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

            # Get top N similar movies (excluding the movie itself)
            sim_scores = sim_scores[1 : top_n + 1]

            # Create list of recommendations with scores
            recommendations = [
                {"title": self.df["title"].iloc[i], "similarity_score": float(score)}
                for i, score in sim_scores
            ]

            return recommendations

        except IndexError:
            return f"Movie titled '{title}' not found in the dataset."

    def search_movies(self, query: str, limit: int = 10) -> List[str]:
        matches = self.df[self.df["title"].str.contains(query, case=False, na=False)]
        return matches["title"].head(limit).tolist()

    def get_all_movies(self) -> List[str]:
        return self.df["title"].tolist()

    def get_movie_count(self) -> int:
        return len(self.df)
