# Movie Recommendation System

Overview
--------
Hybrid movie recommender using MovieLens data. Provides content-based (genre) and item-based collaborative filtering recommendations and a Streamlit frontend.

Quick start
-----------
1. Install dependencies: `pip install -r requirements.txt`
2. (Optional) Set `TMDB_API_KEY` environment variable for posters.
3. Run the app: `streamlit run app.py`

Notes
-----
- The project will attempt to load MovieLens CSV files from `ml-25m/` and build similarity matrices if artifacts are not found in `artifacts/`.
- If you have precomputed `movie_similarity.pkl`, `genre_similarity.pkl`, and `user_movie_matrix.pkl` place them in `artifacts/`.

Deployment
----------
Deploy to Streamlit Cloud or similar platforms. Ensure `TMDB_API_KEY` is set in the environment for poster fetching.
