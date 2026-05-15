import json
import os
import warnings
from functools import lru_cache
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

MODULE_DIR = Path(__file__).resolve().parent
NOTEBOOK_PATH = MODULE_DIR / "MovieRecommendation.ipynb"
if not NOTEBOOK_PATH.exists():
    fallback = MODULE_DIR / "MovieRecommentation.ipynb"
    if fallback.exists():
        NOTEBOOK_PATH = fallback

_SKIP_MARKERS = (
    "!wget",
    "!unzip",
    "google.colab",
    "drive.mount",
    "matplotlib",
    "seaborn",
    "plt.",
    "sns.",
)


def load_movies_ratings(movies_csv='ml-25m/movies.csv', ratings_csv='ml-25m/ratings.csv'):
    if Path(movies_csv).exists() and Path(ratings_csv).exists():
        movies = pd.read_csv(movies_csv)
        ratings = pd.read_csv(ratings_csv)
        return movies, ratings
    raise FileNotFoundError('movies.csv or ratings.csv not found. Provide MovieLens files or notebook-generated artifacts.')


def _cell_source(cell):
    source = cell.get('source', '')
    if isinstance(source, list):
        return ''.join(source)
    return source or ''


def _should_execute(code: str) -> bool:
    if not code.strip():
        return False
    if any(marker in code for marker in _SKIP_MARKERS):
        return False
    if '>= 200' in code and ('active_users' in code or 'popular_movies' in code):
        return False
    return True


@lru_cache(maxsize=1)
def load_notebook_namespace():
    if not NOTEBOOK_PATH.exists():
        raise FileNotFoundError(f'Notebook not found: {NOTEBOOK_PATH}')

    with NOTEBOOK_PATH.open('r', encoding='utf-8') as handle:
        notebook = json.load(handle)

    namespace = {
        '__name__': '__notebook__',
        'pd': pd,
        'np': np,
        'os': os,
        'warnings': warnings,
        'cosine_similarity': cosine_similarity,
    }
    warnings.filterwarnings('ignore')
    for index, cell in enumerate(notebook.get('cells', []), start=1):
        if cell.get('cell_type') != 'code':
            continue
        code = _cell_source(cell)
        if not _should_execute(code):
            continue
        modified_code = code
        modified_code = modified_code.replace('>= 200', '>= 20')
        exec(compile(modified_code, f'{NOTEBOOK_PATH.name}:cell_{index}', 'exec'), namespace)

    return namespace


def build_notebook_artifacts(*args, **kwargs):
    """Build recommendation artifacts directly without notebook filtering cells."""
    movies, ratings = load_movies_ratings()
    min_ratings_per_user = kwargs.get('min_ratings_per_user', 20)
    min_ratings_per_movie = kwargs.get('min_ratings_per_movie', 20)
    
    # Merge data
    data = pd.merge(ratings, movies, on='movieId')
    
    # Filter users
    user_counts = data['userId'].value_counts()
    active_users = user_counts[user_counts >= min_ratings_per_user].index
    data_filtered = data[data['userId'].isin(active_users)]
    
    # Filter movies
    movie_counts = data_filtered['title'].value_counts()
    popular_movies = movie_counts[movie_counts >= min_ratings_per_movie].index
    data_filtered = data_filtered[data_filtered['title'].isin(popular_movies)]
    
    # Create user-movie matrix
    user_movie_matrix = data_filtered.pivot_table(index='userId', columns='title', values='rating').fillna(0)
    
    # Calculate movie similarity
    movie_similarity = cosine_similarity(user_movie_matrix.T)
    movie_similarity_df = pd.DataFrame(
        movie_similarity,
        index=user_movie_matrix.columns,
        columns=user_movie_matrix.columns
    )
    
    # Calculate genre similarity
    genres_data = movies[['movieId', 'genres']].copy()
    genres_data['genre_list'] = genres_data['genres'].str.split('|')
    all_genres = set()
    for genres_list in genres_data['genre_list']:
        all_genres.update(genres_list)
    
    genre_vectors = []
    for genres_list in genres_data['genre_list']:
        vector = [1 if genre in genres_list else 0 for genre in sorted(all_genres)]
        genre_vectors.append(vector)
    
    genre_similarity = cosine_similarity(genre_vectors)
    genre_similarity_df = pd.DataFrame(
        genre_similarity,
        index=movies['title'],
        columns=movies['title']
    )
    
    return {
        'movies': movies,
        'ratings': ratings,
        'data': data,
        'user_movie_matrix': user_movie_matrix,
        'genres_df': None,
        'genres_with_id': None,
        'genre_similarity_df': genre_similarity_df,
        'movie_similarity_df': movie_similarity_df,
    }


def get_content_based_recommendations(movie_title, genre_similarity_df, num_recommendations=10):
    if genre_similarity_df is None or genre_similarity_df.empty:
        return []
    if movie_title not in genre_similarity_df.index:
        return []

    scores = genre_similarity_df[movie_title].sort_values(ascending=False)
    scores = scores.drop(index=movie_title, errors='ignore')
    return scores.head(num_recommendations).index.tolist()


def get_movie_recommendations(userId, user_movie_matrix, movie_similarity_df, num_recommendations=10):
    if user_movie_matrix is None or user_movie_matrix.empty:
        return []
    if movie_similarity_df is None or movie_similarity_df.empty:
        return []
    if userId not in user_movie_matrix.index:
        return []

    user_ratings = user_movie_matrix.loc[userId]
    watched_movies = user_ratings[user_ratings > 0].index.tolist()
    if not watched_movies:
        return []

    candidate_scores = pd.Series(dtype=float)
    for movie in watched_movies:
        if movie not in movie_similarity_df.index:
            continue
        candidate_scores = candidate_scores.add(movie_similarity_df[movie], fill_value=0)

    candidate_scores = candidate_scores.drop(index=watched_movies, errors='ignore')
    return candidate_scores.sort_values(ascending=False).head(num_recommendations).index.tolist()


# Backward-compatible alias for older callers.
def get_similar_movies_by_item(movie_title, movie_similarity_df, num_recommendations=10):
    if movie_similarity_df is None or movie_similarity_df.empty:
        return []
    if movie_title not in movie_similarity_df.index:
        return []
    scores = movie_similarity_df[movie_title].sort_values(ascending=False).drop(movie_title, errors='ignore')
    return scores.head(num_recommendations).index.tolist()
