from recommendation import (
    load_movies_ratings,
    build_cleaned_data,
    compute_item_similarity,
    compute_genre_similarity,
    get_content_based_recommendations,
    get_similar_movies_by_item,
)

def main():
    try:
        movies, ratings = load_movies_ratings()
        data, user_matrix = build_cleaned_data(movies, ratings, min_ratings_per_user=20, min_ratings_per_movie=20)
        movie_sim = compute_item_similarity(user_matrix)
        genre_sim = compute_genre_similarity(movies)

        samples = ['Interstellar (2014)', 'Inception (2010)', 'Toy Story (1995)', 'The Martian (2015)']
        with open('rec_results.txt', 'w', encoding='utf-8') as f:
            for s in samples:
                cs = get_content_based_recommendations(s, genre_sim, num_recommendations=10)
                isr = get_similar_movies_by_item(s, movie_sim, num_recommendations=10)
                f.write(f"Sample: {s}\n")
                f.write(f" Content-based: {cs}\n")
                f.write(f" Item-based: {isr}\n\n")
        print('Report written to rec_results.txt')
    except Exception as e:
        print('Error generating report:', e)

if __name__ == '__main__':
    main()
