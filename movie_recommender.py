import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("tmdb_5000_movies.csv")   # <-- your file

# Combine cast + crew as features
df['combined'] = df['cast'] + " " + df['crew']

# Select required columns
df = df[['title', 'combined']].dropna()

# Convert text to numbers
vectorizer = CountVectorizer(stop_words='english')
matrix = vectorizer.fit_transform(df['combined'])

# Compute similarity
similarity = cosine_similarity(matrix)

# Recommendation function
def recommend(movie):
    movie = movie.lower()

    # Partial match search
    matches = df[df['title'].str.lower().str.contains(movie)]

    if matches.empty:
        print("Movie not found!")
        return

    idx = matches.index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("\nRecommended Movies:")
    for i in scores[1:6]:
        print(df.iloc[i[0]].title)

# Loop
while True:
    user_input = input("\nEnter movie name (or 'exit'): ")

    if user_input.lower() == "exit":
        break

    recommend(user_input)