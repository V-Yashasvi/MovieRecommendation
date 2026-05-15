import os
import joblib
import pandas as pd


def save_pickle(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(obj, path)


def load_pickle(path):
    if os.path.exists(path):
        return joblib.load(path)
    return None


def load_cleaned_csv(path='cleaned_movies_data.csv'):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def get_movie_titles_from_matrix(user_movie_matrix):
    if user_movie_matrix is None:
        return []
    return list(user_movie_matrix.columns)
