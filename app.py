import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("🎬 Movie Recommendation System")

# Load dataset (your current file)
df = pd.read_csv("tmdb_5000_movies.csv")

# Clean column names
df.columns = df.columns.str.strip()

# Combine features (cast + crew)
df['combined'] = df['cast'].fillna('') + " " + df['crew'].fillna('')

# Keep required columns
df = df[['title', 'combined']].dropna()

# Vectorize
vectorizer = CountVectorizer(stop_words='english')
matrix = vectorizer.fit_transform(df['combined'])

# Similarity
similarity = cosine_similarity(matrix)

# Recommendation function
def recommend(movie):
    movie = movie.lower()

    # Partial match (smart search)
    matches = df[df['title'].str.lower().str.contains(movie)]

    if matches.empty:
        return []

    idx = matches.index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    return [df.iloc[i[0]].title for i in scores[1:11]]

# UI
movie_input = st.text_input("Enter movie name:")

if st.button("Recommend"):
    results = recommend(movie_input)

    if results:
        st.subheader("🎯 Recommended Movies:")
        for movie in results:
            st.write(movie)
    else:
        st.error("Movie not found!")