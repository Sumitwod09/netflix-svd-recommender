from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import joblib

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_assets():
    artifacts = joblib.load(BASE_DIR / 'svd_artifacts.joblib')
    movies_df = pd.read_parquet(BASE_DIR / 'movies_meta.parquet')
    watched_dict = joblib.load(BASE_DIR / 'user_watched.joblib')
    return artifacts, movies_df, watched_dict


artifacts, df_movies, user_watched = load_assets()

st.title("Movie Recommendation Engine (SVD)")
st.caption("Collaborative Filtering via Matrix Factorization (TruncatedSVD) on the Netflix Prize Dataset")

# Sidebar controls
st.sidebar.header("Recommendation Controls")
sample_users = sorted(list(artifacts['user_to_idx'].keys()))[:500]
selected_user = st.sidebar.selectbox("Select User ID:", sample_users)
top_n = st.sidebar.slider("Number of Recommendations:", min_value=5, max_value=20, value=10)

all_genres = sorted(df_movies['genres'].str.split('|').explode().unique().tolist())
selected_genre = st.sidebar.selectbox("Filter by Genre:", ["All"] + all_genres)

# Predict ratings for selected user
u_idx = artifacts['user_to_idx'][selected_user]
pred_scores = artifacts['user_means'][u_idx] + np.dot(
    artifacts['user_factors'][u_idx], artifacts['movie_factors']
)
pred_scores = np.clip(pred_scores, 1.0, 5.0)

watched_set = set(user_watched.get(selected_user, []))
ranked_indices = np.argsort(pred_scores)[::-1]
movie_lookup = df_movies.set_index('movieId').to_dict('index')

recs = []
for m_idx in ranked_indices:
    m_id = artifacts['idx_to_movie'][m_idx]
    if m_id not in watched_set and m_id in movie_lookup:
        info = movie_lookup[m_id]
        if selected_genre == "All" or selected_genre in info['genres']:
            recs.append({
                "Title": info['clean_title'],
                "Release Year": int(info['release_year']) if pd.notnull(info['release_year']) else "N/A",
                "Genres": info['genres'].replace("|", ", "),
                "Predicted Rating": round(float(pred_scores[m_idx]), 2)
            })
    if len(recs) >= top_n:
        break

col1, col2 = st.columns([1, 1.4])

with col1:
    st.subheader(f"User {selected_user} — Watch History ({len(watched_set)} movies)")
    history_rows = [
        {
            "Title": movie_lookup[m]['clean_title'],
            "Genres": movie_lookup[m]['genres'].replace("|", ", ")
        }
        for m in list(watched_set)[:15] if m in movie_lookup
    ]
    st.dataframe(pd.DataFrame(history_rows), use_container_width=True, hide_index=True)

with col2:
    st.subheader(f"Top {top_n} Personalized Recommendations")
    st.dataframe(pd.DataFrame(recs), use_container_width=True, hide_index=True)
