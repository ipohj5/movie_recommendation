import streamlit as st
from main import recommend

st.title("Movie Recommendation System")
movie_title = st.text_input("Enter a movie title:")

if st.button("Recommend"):
    if not movie_title:
        st.warning("Please enter a movie title.")
    recommendations = recommend(movie_title)
    if not recommendations:
        st.warning("Movie title not found. Please enter a valid movie title.")
    columns = st.columns(5)
    for i, (title, details) in enumerate(recommendations.items()):
        with columns[i]:
            st.write(f"**{title}**")
            st.write(f"Year: {details['year']}")
            st.write(f"Rating: {details['rating']}")
            st.write(f"Overview: {details['overview']}")
            if details['poster_url']:
                st.image(details['poster_url'], width='stretch')