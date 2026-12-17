import os
import requests
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("TMDB_API_KEY")

response = requests.get(
    "https://api.themoviedb.org/3/search/movie",
    params={"api_key": API_KEY, "query": "Inception"},
    timeout=10,
)
response.raise_for_status()

for movie in response.json()["results"][:5]:
    print(movie["id"], movie["title"], movie.get("release_date"))