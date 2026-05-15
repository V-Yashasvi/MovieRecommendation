from recommendation import (
    load_movies_ratings,
    build_notebook_artifacts,
)
from utils import save_pickle
import os


def main():
    movies, ratings = load_movies_ratings()
    artifacts = build_notebook_artifacts(movies, ratings, min_ratings_per_user=20, min_ratings_per_movie=20)

    os.makedirs('artifacts', exist_ok=True)
    save_pickle(artifacts['user_movie_matrix'], 'artifacts/user_movie_matrix.pkl')
    save_pickle(artifacts['movie_similarity_df'], 'artifacts/movie_similarity.pkl')
    save_pickle(artifacts['genre_similarity_df'], 'artifacts/genre_similarity.pkl')
    save_pickle(artifacts['movies'], 'artifacts/movies_df.pkl')
    print('Artifacts saved to artifacts/')


if __name__ == '__main__':
    main()
