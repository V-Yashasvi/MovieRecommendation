import os
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from recommendation import (
    load_movies_ratings,
    build_notebook_artifacts,
    get_content_based_recommendations,
    get_movie_recommendations,
    get_similar_movies_by_item,
)
from utils import load_pickle, load_cleaned_csv
from api_helper import get_poster_for_title, has_tmdb_credentials


st.set_page_config(page_title='Movie Recommendation System', layout='wide')


def make_placeholder_poster(title='No Poster'):
    image = Image.new('RGB', (300, 450), color=(20, 24, 35))
    draw = ImageDraw.Draw(image)
    border_color = (82, 115, 179)
    draw.rounded_rectangle((10, 10, 290, 440), radius=18, outline=border_color, width=3)
    try:
        font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 28)
    except Exception:
        font = ImageFont.load_default()
    text = title if title else 'No Poster'
    bbox = draw.multiline_textbbox((0, 0), text, font=font, align='center')
    x = (300 - (bbox[2] - bbox[0])) / 2
    y = (450 - (bbox[3] - bbox[1])) / 2
    draw.multiline_text((x, y), text, fill=(235, 240, 250), font=font, align='center')
    return image


def load_or_build_artifacts():
    base = 'artifacts'
    try:
        artifacts = {
            'movie_similarity_df': load_pickle(os.path.join(base, 'movie_similarity.pkl')),
            'genre_similarity_df': load_pickle(os.path.join(base, 'genre_similarity.pkl')),
            'user_movie_matrix': load_pickle(os.path.join(base, 'user_movie_matrix.pkl')),
            'movies': load_pickle(os.path.join(base, 'movies_df.pkl')),
        }
        if artifacts['movie_similarity_df'] is not None and artifacts['genre_similarity_df'] is not None and artifacts['user_movie_matrix'] is not None:
            return artifacts
    except Exception:
        pass

    try:
        movies, ratings = load_movies_ratings()
        artifacts = build_notebook_artifacts(movies, ratings, min_ratings_per_user=20, min_ratings_per_movie=20)
        return artifacts
    except Exception:
        pass

    # Fallback: try cleaned CSV
    cleaned = load_cleaned_csv()
    if cleaned is not None:
        st.warning('Found cleaned CSV — please run preprocessing script to build similarity matrices.')

    return {}


art = load_or_build_artifacts()

movies_df = art.get('movies')
genre_similarity_df = art.get('genre_similarity_df')
movie_similarity_df = art.get('movie_similarity_df')
user_movie_matrix = art.get('user_movie_matrix')

st.title('Movie Recommendation System')
st.subheader('Notebook-based movie recommendation demo')
st.write('This app uses the same data preparation and recommendation logic as the notebook.')

with st.sidebar:
    st.header('About')
    st.write('Recommendations are produced from the notebook logic using cosine similarity.')
    st.markdown('**Instructions**: Select a movie, then click Recommend.')
    if not has_tmdb_credentials():
        st.warning('TMDB key/token not set — posters will be unavailable. Add TMDB_API_KEY or TMDB_READ_ACCESS_TOKEN in .env.')

movie_list = []
if genre_similarity_df is not None and not genre_similarity_df.empty:
    movie_list = list(genre_similarity_df.index)
elif user_movie_matrix is not None and not user_movie_matrix.empty:
    movie_list = list(user_movie_matrix.columns)
elif movies_df is not None and not movies_df.empty:
    movie_list = movies_df['title'].tolist()

selected = st.selectbox('Choose a movie', options=[''] + movie_list)

num_rec = st.slider('Number of recommendations', 1, 20, 10)

if st.button('Recommend'):
    if not selected:
        st.error('Please select a movie from the list.')
    else:
        with st.spinner('Generating Recommendations...'):
            content_recs = get_content_based_recommendations(selected, genre_similarity_df, num_recommendations=num_rec)
            item_recs = get_similar_movies_by_item(selected, movie_similarity_df, num_recommendations=num_rec)

            recs = []
            for candidate in content_recs + item_recs:
                if candidate not in recs and candidate != selected:
                    recs.append(candidate)

            if not recs:
                st.info('No recommendations found for this movie.')
            else:
                st.markdown('### Recommendations')
                cols = st.columns(5)
                for idx, movie in enumerate(recs[:num_rec]):
                    with cols[idx % 5]:
                        poster = get_poster_for_title(movie)
                        if poster:
                            st.image(poster, width=200)
                        else:
                            st.image(make_placeholder_poster(), width=200)

                        meta = None
                        if movies_df is not None and not movies_df.empty:
                            try:
                                row = movies_df[movies_df['title'] == movie]
                                if not row.empty:
                                    meta = row.iloc[0]
                            except Exception:
                                meta = None

                        st.markdown(f'**{movie}**')
                        if meta is not None:
                            st.write(meta.get('genres', 'Unknown'))
                        else:
                            st.write('Genre unavailable')
