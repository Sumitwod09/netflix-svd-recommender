from pathlib import Path
from html import escape

import streamlit as st
import pandas as pd
import numpy as np
import joblib


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CineMatch | Movie Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent


# =========================================================
# 2. DESIGN SYSTEM
# =========================================================

st.markdown("""
<style>

/* GLOBAL */

.stApp {
    background: #0c0e10;
    color: #e8ecef;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding: 2rem 2.5rem 4rem 2.5rem;
}

h1, h2, h3 {
    color: #f2f5f5 !important;
    letter-spacing: -0.7px;
}

p, label, span {
    font-family: Inter, sans-serif;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #111416;
    border-right: 1px solid #252b2d;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 2rem;
}

/* HEADER */

.brand {
    color: #00d9a0;
    font-size: 0.8rem;
    font-weight: 800;
    letter-spacing: 3px;
    margin-bottom: 12px;
}

.hero-title {
    font-size: clamp(2rem, 4vw, 3.2rem);
    font-weight: 800;
    letter-spacing: -2px;
    line-height: 1.1;
    color: #f5f7f7;
}

.hero-description {
    color: #858e91;
    font-size: 0.95rem;
    margin-top: 10px;
    margin-bottom: 25px;
}

.hero-line {
    height: 1px;
    background: linear-gradient(
        90deg, #00d9a0, #26312e, transparent
    );
    margin: 25px 0;
}

/* METRIC CARDS */

.metric-card {
    background: linear-gradient(145deg, #191f20, #121617);
    border: 1px solid #293131;
    border-radius: 12px;
    padding: 20px;
    min-height: 112px;
}

.metric-label {
    color: #8d999a;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.3px;
}

.metric-value {
    color: #00d9a0;
    font-size: 1.8rem;
    font-weight: 800;
    margin-top: 10px;
    letter-spacing: -1px;
}

.metric-subtitle {
    color: #697475;
    font-size: 0.75rem;
    margin-top: 3px;
}

/* SECTION HEADINGS */

.section-kicker {
    color: #00d9a0;
    font-size: 0.7rem;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 7px;
}

.section-heading {
    font-size: 1.65rem;
    font-weight: 750;
    letter-spacing: -0.8px;
    color: #f2f5f5;
}

.section-description {
    color: #7f8b8d;
    font-size: 0.85rem;
    margin-top: 4px;
}

/* SIDEBAR TEXT */

.sidebar-heading {
    color: #00d9a0;
    font-size: 0.75rem;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 5px;
}

.sidebar-description {
    color: #778182;
    font-size: 0.8rem;
    margin-bottom: 25px;
}

/* INPUTS */

.stTextInput input,
.stSelectbox div[data-baseweb="select"] > div,
.stMultiSelect div[data-baseweb="select"] > div {
    background: #191f20;
    border-color: #303a3b;
    color: #edf2f1;
}

.stProgress > div > div > div > div {
    background-color: #00d9a0;
}

/* TABLE */

div[data-testid="stDataFrame"] {
    border: 1px solid #293234;
    border-radius: 10px;
    overflow: hidden;
}

/* ALERTS */

div[data-testid="stAlert"] {
    background: #17221f;
    border: 1px solid #28463c;
    border-radius: 10px;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #596465;
    font-size: 0.75rem;
    padding-top: 35px;
    letter-spacing: 0.4px;
}

/* RESPONSIVE */

@media (max-width: 768px) {
    .block-container {
        padding: 1.5rem 1rem 3rem 1rem;
    }

    .hero-title {
        font-size: 2.2rem;
    }

    .metric-card {
        padding: 14px;
    }

    .metric-value {
        font-size: 1.4rem;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD MODEL AND DATA
# =========================================================

@st.cache_resource
def load_assets():
    artifacts = joblib.load(BASE_DIR / "svd_artifacts.joblib")
    movies_df = pd.read_parquet(BASE_DIR / "movies_meta.parquet")
    watched_dict = joblib.load(BASE_DIR / "user_watched.joblib")

    movies_df = movies_df.copy()
    movies_df["genres"] = movies_df["genres"].fillna("Unknown").astype(str)
    movies_df["clean_title"] = movies_df["clean_title"].fillna("Unknown Title").astype(str)

    return artifacts, movies_df, watched_dict


try:
    artifacts, df_movies, user_watched = load_assets()
except FileNotFoundError as e:
    st.error(f"Required project file not found: {e}")
    st.stop()
except Exception as e:
    st.error(f"Unable to load recommendation assets: {e}")
    st.stop()


# =========================================================
# 4. SIDEBAR - USER CONTROLS
# =========================================================

with st.sidebar:
    st.markdown('<div class="sidebar-heading">CINEMATCH</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-description">Your personalized movie discovery engine.</div>',
        unsafe_allow_html=True
    )

    st.divider()
    st.markdown("### Discovery Settings")

    # USER SELECTION
    all_users = sorted(artifacts["user_to_idx"].keys())
    if not all_users:
        st.error("No users available in the model.")
        st.stop()

    selected_user = st.selectbox(
        "Select User",
        all_users,
        help="Choose a user from the Netflix dataset."
    )

    # GENRE SELECTION
    genre_values = (
        df_movies["genres"]
        .str.split("|")
        .explode()
        .dropna()
        .unique()
        .tolist()
    )

    all_genres = sorted(
        genre for genre in genre_values
        if genre and genre not in ("Unknown", "(no genres listed)")
    )

    selected_genres = st.multiselect(
        "Select Your Genres",
        options=all_genres,
        default=[],
        placeholder="Choose one or more genres...",
        help="Select multiple genres. Movies matching at least one selected genre will be recommended."
    )

    # NUMBER OF RECOMMENDATIONS
    top_n = st.slider(
        "Number of Recommendations",
        min_value=5,
        max_value=20,
        value=10,
        step=5
    )

    # MOVIE SEARCH
    title_search = st.text_input(
        "Search Movie Title",
        placeholder="e.g. Toy Story..."
    )

    st.divider()

    # MODEL INFORMATION
    st.markdown("### About the Model")
    st.caption("Recommendation Algorithm")
    st.markdown("**Truncated Singular Value Decomposition**")
    st.caption("Collaborative filtering using latent user and movie factors.")

    with st.expander("Technical Details"):
        st.write("Dataset: Netflix Prize / Movie Metadata")
        st.write(f"Users: {len(artifacts['user_to_idx']):,}")
        st.write(f"Movies: {len(artifacts['idx_to_movie']):,}")
        st.write(f"Latent Factors: {artifacts['user_factors'].shape[1]}")

    st.divider()
    st.caption("CINEMATCH · ML PROJECT")


# =========================================================
# 5. MAIN HEADER
# =========================================================

st.markdown('<div class="brand">CINEMATCH / MOVIE INTELLIGENCE</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-title">Discover your next<br>favorite movie.</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="hero-description">Personalized recommendations powered by collaborative filtering.</div>',
    unsafe_allow_html=True
)
st.markdown('<div class="hero-line"></div>', unsafe_allow_html=True)


# =========================================================
# 6. SVD RECOMMENDATION ENGINE
# =========================================================

u_idx = artifacts["user_to_idx"][selected_user]
user_avg = float(artifacts["user_means"][u_idx])

pred_scores = user_avg + np.dot(
    artifacts["user_factors"][u_idx],
    artifacts["movie_factors"]
)
pred_scores = np.clip(pred_scores, 1.0, 5.0)

watched_set = set(user_watched.get(selected_user, []))
movie_lookup = df_movies.set_index("movieId").to_dict("index")
movie_to_idx = {
    int(m_id): int(idx)
    for idx, m_id in (
        artifacts["idx_to_movie"].items()
        if isinstance(artifacts["idx_to_movie"], dict)
        else enumerate(artifacts["idx_to_movie"])
    )
}

idx_to_movie = artifacts["idx_to_movie"]
if isinstance(idx_to_movie, dict):
    idx_to_movie = {int(k): v for k, v in idx_to_movie.items()}

ranked_indices = np.argsort(pred_scores)[::-1]
search_query = title_search.strip()

recs = []

for m_idx in ranked_indices:
    if isinstance(idx_to_movie, dict):
        m_id = idx_to_movie.get(int(m_idx))
    else:
        m_id = idx_to_movie[int(m_idx)] if int(m_idx) < len(idx_to_movie) else None

    if m_id is None or m_id in watched_set or m_id not in movie_lookup:
        continue

    info = movie_lookup[m_id]
    movie_genres = str(info["genres"]).split("|")

    # Genre filtering: match ANY selected genre
    if selected_genres and not any(genre in movie_genres for genre in selected_genres):
        continue

    title = str(info["clean_title"])

    # Movie title search
    if search_query and search_query.casefold() not in title.casefold():
        continue

    release_year = info.get("release_year")
    year = int(release_year) if pd.notnull(release_year) else "Year unknown"

    matched_genres = [genre for genre in movie_genres if genre in selected_genres]

    recs.append({
        "Title": title,
        "Year": year,
        "Genres": str(info["genres"]).replace("|", " · "),
        "Score": round(float(pred_scores[m_idx]), 2),
        "Matched Genres": matched_genres,
        "Movie ID": m_id
    })

    if len(recs) >= top_n:
        break


# =========================================================
# 7. USER PROFILE OVERVIEW
# =========================================================

st.markdown('<div class="section-kicker">YOUR PROFILE</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="section-heading">Welcome, User #{escape(str(selected_user))}</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="section-description">Here is a snapshot of your movie preferences.</div>',
    unsafe_allow_html=True
)

st.write("")

m1, m2, m3, m4 = st.columns(4)

metrics = [
    (m1, "USER ID", f"#{selected_user}", "Selected profile"),
    (m2, "MOVIES WATCHED", f"{len(watched_set):,}", "Recorded titles"),
    (m3, "AVERAGE RATING", f"{user_avg:.2f}/5", "Historical user average"),
    (m4, "RECOMMENDATIONS", f"{len(recs)}", "Matching unwatched titles")
]

for col, label, value, subtitle in metrics:
    with col:
        metric_html = f"""
<div class="metric-card">
<div class="metric-label">{escape(label)}</div>
<div class="metric-value">{escape(str(value))}</div>
<div class="metric-subtitle">{escape(subtitle)}</div>
</div>
"""
        st.markdown(metric_html, unsafe_allow_html=True)


# =========================================================
# 8. RECOMMENDATION SECTION - NATIVE STREAMLIT UI
# =========================================================

st.write("")
st.divider()

st.markdown('<div class="section-kicker">CURATED FOR YOU</div>', unsafe_allow_html=True)
st.markdown('<div class="section-heading">What Should You Watch?</div>', unsafe_allow_html=True)

if selected_genres:
    st.caption("Selected genres: " + " · ".join(selected_genres))
else:
    st.caption("Explore recommendations across all genres.")

st.caption(f"{len(recs)} matching movies · Ranked by predicted preference")
st.write("")

if recs:
    for i in range(0, len(recs), 2):
        cols = st.columns(2, gap="medium")

        for j, col in enumerate(cols):
            idx = i + j
            if idx >= len(recs):
                break

            movie = recs[idx]

            with col:
                with st.container(border=True):
                    st.caption(f"TOP PICK / {idx + 1:02d}")
                    st.subheader(movie["Title"])
                    st.caption(f'{movie["Year"]} · {movie["Genres"]}')

                    st.divider()

                    st.metric(
                        label="Predicted Rating",
                        value=f'{movie["Score"]:.2f} / 5.00'
                    )
                    st.progress(movie["Score"] / 5.0)

                    with st.expander("Why this movie?"):
                        st.write(
                            "The SVD model ranked this movie using "
                            "the selected user's learned preferences "
                            "and the movie's latent factors."
                        )

                        if movie["Matched Genres"]:
                            st.write(
                                "**Matching genres:** "
                                + ", ".join(movie["Matched Genres"])
                            )
                        else:
                            st.write(
                                "**Genre selection:** "
                                "Recommendations across all genres."
                            )

                        st.write(f'**Recommendation rank:** #{idx + 1}')

else:
    # Check if the searched movie exists in the user's already-watched list or catalog
    watched_matches = []
    unmatched_genre_matches = []

    if search_query:
        for m_id, info in movie_lookup.items():
            title_str = str(info["clean_title"])
            if search_query.casefold() in title_str.casefold():
                m_idx = movie_to_idx.get(int(m_id))
                score_txt = f" (Predicted: {pred_scores[m_idx]:.2f}/5)" if m_idx is not None else ""
                if m_id in watched_set:
                    watched_matches.append(f"{title_str}{score_txt}")
                else:
                    unmatched_genre_matches.append(title_str)

    if watched_matches:
        st.info(
            f"**Already Watched by User #{selected_user}:** {', '.join(watched_matches[:5])}. "
            "Recommendations exclude movies already in Watch History—clear the search box to view unwatched Top Picks."
        )
    elif unmatched_genre_matches and selected_genres:
        st.info(
            f"Found **{', '.join(unmatched_genre_matches[:5])}**, but it doesn't match your selected genres "
            f"({', '.join(selected_genres)}). Clear the genre filter to view it."
        )
    else:
        st.info(
            "No matching unwatched movies found. "
            "Try a different title, select more genres, or clear your search filter."
        )


# =========================================================
# 9. WATCH HISTORY
# =========================================================

st.write("")
st.markdown('<div class="hero-line"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-kicker">YOUR COLLECTION</div>', unsafe_allow_html=True)
st.markdown('<div class="section-heading">Watch History</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="section-description">Previously watched movies for User #{escape(str(selected_user))}.</div>',
    unsafe_allow_html=True
)

st.write("")

sorted_watched = sorted(
    watched_set,
    key=lambda m: str(movie_lookup.get(m, {}).get("clean_title", "")).casefold()
)

history_rows = []
for m in sorted_watched:
    if m not in movie_lookup:
        continue

    info = movie_lookup[m]
    title_str = str(info["clean_title"])

    # Also filter Watch History when user searches a title
    if search_query and search_query.casefold() not in title_str.casefold():
        continue

    release_year = info.get("release_year")
    year = int(release_year) if pd.notnull(release_year) else None

    history_rows.append({
        "Movie Title": title_str,
        "Year": year,
        "Genres": str(info["genres"]).replace("|", " · ")
    })

    if not search_query and len(history_rows) >= 20:
        break

if history_rows:
    hist_df = pd.DataFrame(history_rows)

    st.dataframe(
        hist_df,
        use_container_width=True,
        hide_index=True,
        height=min(400, 45 + len(hist_df) * 38),
        column_config={
            "Movie Title": st.column_config.TextColumn("Movie Title", width="large"),
            "Year": st.column_config.NumberColumn("Release Year", format="%d", width="small"),
            "Genres": st.column_config.TextColumn("Genres", width="large")
        }
    )

    if search_query:
        st.caption(f"Showing {len(history_rows)} matching title(s) in Watch History.")
    else:
        st.caption(f"Showing {len(history_rows)} of {len(watched_set):,} recorded movies.")
else:
    if search_query:
        st.info(f"No movies matching '{search_query}' in User #{selected_user}'s Watch History.")
    else:
        st.info("No watch history available for this user.")


# =========================================================
# 10. FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        CINEMATCH · POWERED BY MACHINE LEARNING
        <br>
        PERSONALIZED DISCOVERY THROUGH COLLABORATIVE FILTERING
    </div>
    """,
    unsafe_allow_html=True
)
