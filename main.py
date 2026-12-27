import pandas as pd
import ast
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
import requests
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("TMDB_API_KEY")

def load_data():
    movies = pd.read_csv('tmdb_5000_movies.csv')
    credits = pd.read_csv('tmdb_5000_credits.csv')
    movies = movies.merge(credits, on='title')
    return movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]

def clean_data(movies):
    movies = movies.dropna()
    movies = movies.drop_duplicates()
    movies = movies.reset_index(drop=True)

    movies['genres'] = movies['genres'].apply(names)
    movies['keywords'] = movies['keywords'].apply(names)
    movies['cast'] = movies['cast'].apply(lambda x: names(x)[:3])
    movies['crew'] = movies['crew'].apply(director)

    return movies

def names(text):
    return [d['name'] for d in ast.literal_eval(text)]

def director(text):
    return [d['name'] for d in ast.literal_eval(text)
            if d['job'] == 'Director']

def prepare_data(movies):
    movies['overview'] = movies['overview'].apply(lambda x: x.split())

    for col in ['genres', 'keywords', 'cast', 'crew']:
        movies[col] = movies[col].apply(lambda x: [i.replace(' ', '') for i in x])
    movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']
    movies['tags'] = movies['tags'].apply(lambda x: ' '.join(x).lower())
    ps = PorterStemmer()
    movies['tags'] = movies['tags'].apply(lambda x: ' '.join(ps.stem(w) for w in x.split()))

    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(movies['tags']).toarray()

    return movies,vectors

def recommend(movie, movies, sim):
    index = movies[movies['title'] == movie].index[0]
    scores = list(enumerate(sim[index]))
    scores = sorted(scores, reverse=True, key=lambda x: x[1])
    for i in scores[1:6]:
        title = movies.iloc[i[0]].title
        details = get_movie_details(title)
        print(title)
        print(f"Year: {details['year']}")
        print(f"Rating: {details['rating']}")
        print(f"Overview: {details['overview']}")
        if details['poster_url']:
            print(f"Poster: {details['poster_url']}")

def get_movie_details(title):
    r = requests.get(
        "https://api.themoviedb.org/3/search/movie",
        params={"api_key": API_KEY, "query": title},
        timeout=10,
    )
    r.raise_for_status()
    results = r.json()["results"]
    if not results:
        return None
    m = results[0]
    poster = m.get("poster_path")
    return {
        "title": m["title"],
        "year": (m.get("release_date") or "")[:4],
        "rating": m.get("vote_average"),
        "overview": m.get("overview"),
        "poster_url": f"https://image.tmdb.org/t/p/w342{poster}\n" if poster else None,
    }

def main():
    movies = load_data()
    movies = clean_data(movies)
    movies, vectors = prepare_data(movies)
    sim = cosine_similarity(vectors)
    while True:
        movie = input("Enter a movie title: ")
        if not movie:
            print("No movie title entered. Exiting the program.")
            return
        if movie not in movies['title'].values:
            print("Movie not found. Please try again.")
            continue                                                            
        recommend(movie, movies, sim)

if __name__ == '__main__':
    main()
