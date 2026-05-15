import os
import re
import requests
from requests.exceptions import RequestException
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(BASE_DIR, '.env'))

TMDB_API_KEY = os.environ.get('TMDB_API_KEY')
TMDB_READ_ACCESS_TOKEN = os.environ.get('TMDB_READ_ACCESS_TOKEN')
TMDB_SEARCH_URL = 'https://api.themoviedb.org/3/search/movie'
TMDB_IMAGE_BASE = 'https://image.tmdb.org/t/p/w500'


def has_tmdb_credentials():
    return bool(TMDB_API_KEY or TMDB_READ_ACCESS_TOKEN)


def _query_variants(title):
    variants = [title]
    # Remove trailing year, e.g., "Interstellar (2014)" -> "Interstellar"
    no_year = re.sub(r'\s*\(\d{4}\)\s*$', '', title).strip()
    if no_year and no_year not in variants:
        variants.append(no_year)
    # Remove all parenthetical aliases/noise for better TMDB matching
    no_paren = re.sub(r'\s*\([^)]*\)', '', no_year).strip()
    if no_paren and no_paren not in variants:
        variants.append(no_paren)
    # Handle titles like "Dark Knight, The" -> "The Dark Knight"
    if ', The' in no_paren:
        article_front = no_paren.replace(', The', '')
        article_front = f'The {article_front}'.strip()
        if article_front not in variants:
            variants.append(article_front)
    if ', A' in no_paren:
        article_front = no_paren.replace(', A', '')
        article_front = f'A {article_front}'.strip()
        if article_front not in variants:
            variants.append(article_front)
    return variants


def _request_tmdb_search(query_title):
    auth_attempts = []
    if TMDB_API_KEY:
        auth_attempts.append({'headers': {}, 'params': {'query': query_title, 'api_key': TMDB_API_KEY, 'include_adult': 'false'}})
    if TMDB_READ_ACCESS_TOKEN:
        auth_attempts.append({'headers': {'Authorization': f'Bearer {TMDB_READ_ACCESS_TOKEN}'}, 'params': {'query': query_title, 'include_adult': 'false'}})
    if not auth_attempts:
        return None

    last_error = None
    for attempt in auth_attempts:
        try:
            r = requests.get(
                TMDB_SEARCH_URL,
                params=attempt['params'],
                headers=attempt['headers'],
                timeout=10,
            )
            r.raise_for_status()
            return r.json()
        except RequestException as exc:
            last_error = exc
            continue

    if last_error:
        raise last_error
    return None


def search_movie_tmdb(title):
    """Return best TMDB search result dict for title, preferring entries with poster_path."""
    if not has_tmdb_credentials():
        return None
    try:
        for candidate in _query_variants(title):
            data = _request_tmdb_search(candidate)
            if not data:
                continue
            results = data.get('results', [])
            if not results:
                continue
            with_poster = [item for item in results if item.get('poster_path')]
            return with_poster[0] if with_poster else results[0]

        # Final attempt: parse trailing year and pass explicit year filter
        year_match = re.search(r'\((\d{4})\)\s*$', title)
        if year_match and TMDB_API_KEY:
            candidate_title = re.sub(r'\s*\(\d{4}\)\s*$', '', title).strip()
            r = requests.get(
                TMDB_SEARCH_URL,
                params={
                    'query': candidate_title,
                    'year': year_match.group(1),
                    'api_key': TMDB_API_KEY,
                    'include_adult': 'false',
                },
                timeout=10,
            )
            r.raise_for_status()
            data = r.json()
            results = data.get('results', [])
            if results:
                with_poster = [item for item in results if item.get('poster_path')]
                return with_poster[0] if with_poster else results[0]

        return None
    except RequestException:
        return None


def poster_url_from_tmdb_result(result):
    """Build full poster URL from a TMDB result dict, or return None."""
    if not result:
        return None
    poster_path = result.get('poster_path')
    if not poster_path:
        return None
    return TMDB_IMAGE_BASE + poster_path


def get_poster_for_title(title):
    """Convenience wrapper: search TMDB and return poster URL or None."""
    result = search_movie_tmdb(title)
    return poster_url_from_tmdb_result(result)
