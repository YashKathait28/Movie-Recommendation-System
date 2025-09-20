import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

# ----------------------------
# 1. Sample Movie Dataset (replace with a bigger dataset if needed)
data = {
    "Title": [
        "The Shawshank Redemption", "The Godfather", "The Dark Knight",
        "Pulp Fiction", "The Lord of the Rings", "Forrest Gump",
        "Inception", "Fight Club", "Interstellar", "The Matrix"
    ],
    "Genre": [
        "Drama", "Crime Drama", "Action Crime", "Crime Drama",
        "Fantasy Adventure", "Drama Romance", "Sci-Fi Thriller",
        "Drama Thriller", "Sci-Fi Adventure", "Sci-Fi Action"
    ],
    "Description": [
        "Two imprisoned men bond over a number of years, finding solace and redemption.",
        "The aging patriarch of an organized crime dynasty transfers control to his son.",
        "Batman faces the Joker, a criminal mastermind wreaking havoc on Gotham.",
        "The lives of two mob hitmen intertwine with other stories of violence and redemption.",
        "A hobbit embarks on a journey to destroy a powerful ring.",
        "The story of Forrest, a simple man with extraordinary life experiences.",
        "A thief who steals corporate secrets through dream-sharing technology.",
        "An insomniac forms an underground fight club with a soap maker.",
        "Explorers travel through a wormhole in space to ensure humanity’s survival.",
        "A computer hacker learns about the true nature of his reality."
    ]
}

df = pd.DataFrame(data)

# ----------------------------
# 2. Feature Extraction
df["Content"] = df["Genre"] + " " + df["Description"]
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(df["Content"])

# ----------------------------
# 3. Cosine Similarity
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# ----------------------------
# 4. Recommendation Function
def recommend_movie(title, n=5):
    if title not in df["Title"].values:
        return f"❌ Movie '{title}' not found in database."
    
    idx = df[df["Title"] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]
    recommendations = [df.iloc[i[0]]["Title"] for i in sim_scores]
    
    return recommendations

# ----------------------------
# 5. Example Run
print("🎬 Movies in database:\n", df["Title"].tolist())
movie_name = "Inception"
print(f"\n✅ Recommended movies for '{movie_name}':")
print(recommend_movie(movie_name))
