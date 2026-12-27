import pandas as pd
import ast
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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

def similarity(vectors):
    return cosine_similarity(vectors)

def recommend(movie, movies, sim):
    index = movies[movies['title'] == movie].index[0]
    scores = list(enumerate(sim[index]))
    scores = sorted(scores, reverse=True, key=lambda x: x[1])
    for i in scores[1:6]:
        print(movies.iloc[i[0]].title)

def main():
    movies = load_data()
    movies = clean_data(movies)
    movies, vectors = prepare_data(movies)
    sim = similarity(vectors)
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
