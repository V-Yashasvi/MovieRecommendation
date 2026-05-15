from recommendation import (
    load_movies_ratings,
    build_notebook_artifacts,
    get_content_based_recommendations,
    get_movie_recommendations,
)
import os


def main():
    built = False
    try:
        movies, ratings = load_movies_ratings()
        print('Found MovieLens CSVs')
        artifacts = build_notebook_artifacts(movies, ratings, min_ratings_per_user=20, min_ratings_per_movie=20)
        user_matrix = artifacts['user_movie_matrix']
        movie_sim = artifacts['movie_similarity_df']
        genre_sim = artifacts['genre_similarity_df']
        print('User-movie matrix shape:', user_matrix.shape)
        print('movie_sim shape:', movie_sim.shape)
        print('genre_sim shape:', genre_sim.shape)

        samples = ['Interstellar (2014)', 'Interstellar', 'Inception (2010)', 'Toy Story (1995)', 'The Martian (2015)']
        for s in samples:
            cs = get_content_based_recommendations(s, genre_sim, num_recommendations=5)
            isr = get_movie_recommendations(user_matrix.index[0], user_matrix, movie_sim, num_recommendations=5) if not user_matrix.empty else []
            print('\nSample:', s)
            print(' Content-based:', cs)
            print(' Collaborative (first user):', isr)
        built = True
    except FileNotFoundError as e:
        print('MovieLens CSVs not found:', e)
    except Exception as e:
        print('Error building from CSVs:', e)

    if not built:
        if os.path.exists('cleaned_movies_data.csv'):
            print('Found cleaned_movies_data.csv — but streaming tests require full preprocessing.')
        else:
            print('No data artifacts found (ml-25m or cleaned CSVs). Cannot run meaningful recommendation tests.')


if __name__ == '__main__':
    main()
