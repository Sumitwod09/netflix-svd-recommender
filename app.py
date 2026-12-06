
from pathlib import Path
from html import escape

import streamlit as st
import pandas as pd
import numpy as np
import joblib


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CineMatch | Movie Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent


# =========================================================
# DESIGN SYSTEM
# =========================================================

st.markdown("""
<style>

/* ---------- Global ---------- */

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

p, label, span {
    font-family: Inter, sans-serif;
}

h1, h2, h3 {
    color: #f2f5f5 !important;
    letter-spacing: -0.7px;
}

[data-testid="stSidebar"] {
    background: #111416;
    border-right: 1px solid #252b2d;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 2rem;
}

/* ---------- Header ---------- */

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

/* ---------- Metric cards ---------- */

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

/* ---------- Section headings ---------- */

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

/* ---------- Movie cards ---------- */

.movie-card {
    background: linear-gradient(145deg, #191f21, #121617);
    border: 1px solid #293234;
    border-radius: 12px;
    padding: 20px;
    min-height: 175px;
    margin-bottom: 15px;
    transition: border-color 0.2s ease,
                transform 0.2s ease;
}

.movie-card:hover {
    border-color: #00b889;
    transform: translateY(-2px);
}

.movie-rank {
    color: #00d9a0;
    font-size: 0.7rem;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin-bottom: 12px;
}

.movie-title {
    font-size: 1.08rem;
    font-weight: 750;
    color: #f0f4f3;
    line-height: 1.35;
    margin-bottom: 8px;
}

.movie-meta {
    color: #879293;
    font-size: 0.78rem;
    margin-bottom: 18px;
}

.movie-score-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
}

.movie-score-label {
    color: #859191;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.7px;
}

.movie-score {
    color: #00d9a0;
    font-size: 0.95rem;
    font-weight: 800;
}

.score-track {
    width: 100%;
    height: 5px;
    background: #303a39;
    border-radius: 10px;
    overflow: hidden;
}

.score-fill {
    height: 100%;
    background: linear-gradient(90deg, #008f6b, #00e5a8);
    border-radius: 10px;
}

/* ---------- Sidebar ---------- */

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

/* ---------- Other elements ---------- */

.stTextInput input,
.stSelectbox div[data-baseweb="select"] > div {
    background: #191f20;
    border-color: #303a3b;
    color: #edf2f1;
}

.stSlider [data-baseweb="slider"] {
    color: #00d9a0;
}

.stProgress > div > div > div > div {
    background-color: #00d9a0;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #293234;
    border-radius: 10px;
}

div[data-testid="stAlert"] {
    background: #17221f;
    border: 1px solid #28463c;
    border-radius: 10px;
}

hr {
    border-color: #293234;
}

.footer {
    text-align: center;
    color: #596465;
    font-size: 0.75rem;
    padding-top: 35px;
    letter-spacing: 0.4px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL AND DATA
# =========================================================

@st.cache_resource
def load_assets():
    artifacts = joblib.load(BASE_DIR / "svd_artifacts.joblib")
    movies_df = pd.read_parquet(BASE_DIR / "movies_meta.parquet")
    watched_dict = joblib.load(BASE_DIR / "user_watched.joblib")

    movies_df = movies_df.copy()

    movies_df["genres"] = movies_df["genres"].fillna("Unknown")
    movies_df["clean_title"] = movies_df["clean_title"].fillna("Unknown Title")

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
# SIDEBAR - USER CONTROLS
# =========================================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-heading">CINEMATCH</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-description">'
        'Your personalized movie discovery engine.'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### Discovery Settings")

    all_users = sorted(artifacts["user_to_idx"].keys())

    selected_user = st.selectbox(
        "Select User",
        all_users,
        help="Choose a user from the Netflix dataset."
    )

    genre_values = (
        df_movies["genres"]
        .str.split("|")
        .explode()
        .dropna()
        .unique()
        .tolist()
    )

    all_genres = sorted(
        [g for g in genre_values if g and g != "(no genres listed)"]
    )

    selected_genre = st.selectbox(
        "Filter by Genre",
        ["All Genres"] + all_genres
    )

    top_n = st.slider(
        "Number of Recommendations",
        min_value=5,
        max_value=20,
        value=10,
        step=5
    )

    title_search = st.text_input(
        "Search Movie Title",
        placeholder="e.g. Inception..."
    )

    st.divider()

    st.markdown("### About the Model")

    st.caption("Recommendation Algorithm")

    st.markdown("**Truncated Singular Value Decomposition**")

    st.caption(
        "Collaborative filtering using latent user and movie factors."
    )

    with st.expander("Technical Details"):

        st.write("Dataset: Netflix Prize / Movie Metadata")

        st.write(
            f"Users: {len(artifacts['user_to_idx']):,}"
        )

        st.write(
            f"Movies: {len(artifacts['idx_to_movie']):,}"
        )

        st.write(
            f"Latent factors: {artifacts['user_factors'].shape[1]}"
        )

    st.divider()

    st.caption("CINEMATCH · ML PROJECT")


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="brand">CINEMATCH / MOVIE INTELLIGENCE</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-title">Discover your next<br>'
    'favorite movie.</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-description">'
    'Personalized recommendations powered by collaborative filtering.'
    '</div>',
    unsafe_allow_html=True
)

st.markdown('<div class="hero-line"></div>', unsafe_allow_html=True)


# =========================================================
# RECOMMENDATION ENGINE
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

ranked_indices = np.argsort(pred_scores)[::-1]

recs = []

for m_idx in ranked_indices:

    m_id = artifacts["idx_to_movie"][m_idx]

    if m_id in watched_set or m_id not in movie_lookup:
        continue

    info = movie_lookup[m_id]

    if (
        selected_genre != "All Genres"
        and selected_genre not in str(info["genres"]).split("|")
    ):
        continue

    title = str(info["clean_title"])

    if (
        title_search.strip()
        and title_search.strip().casefold() not in title.casefold()
    ):
        continue

    release_year = info.get("release_year")

    year = (
        int(release_year)
        if pd.notnull(release_year)
        else "Year unknown"
    )

    recs.append({
        "Title": title,
        "Year": year,
        "Genres": str(info["genres"]).replace("|", " · "),
        "Score": round(float(pred_scores[m_idx]), 2),
        "Movie ID": m_id
    })

    if len(recs) >= top_n:
        break


# =========================================================
# USER OVERVIEW
# =========================================================

st.markdown(
    '<div class="section-kicker">YOUR PROFILE</div>',
    unsafe_allow_html=True
)

st.markdown(
    f'<div class="section-heading">Welcome, User #{escape(str(selected_user))}</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Here is a snapshot of your movie preferences.'
    '</div>',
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

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{escape(label)}</div>
                <div class="metric-value">{escape(str(value))}</div>
                <div class="metric-subtitle">{escape(subtitle)}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# =========================================================
# RECOMMENDATIONS
# =========================================================

st.write("")
st.markdown('<div class="hero-line"></div>', unsafe_allow_html=True)

left, right = st.columns([3, 1])

with left:

    st.markdown(
        '<div class="section-kicker">CURATED FOR YOU</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-heading">Recommended Movies</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Ranked by predicted user preference. Already-watched movies are excluded.'
        '</div>',
        unsafe_allow_html=True
    )

with right:

    st.markdown("")

    st.caption(
        f"{len(recs)} matching titles"
    )


if recs:

    # Display cards in two columns.

    for i in range(0, len(recs), 2):

        cols = st.columns(2)

        for j, col in enumerate(cols):

            idx = i + j

            if idx >= len(recs):
                break

            movie = recs[idx]

            score_percent = movie["Score"] / 5 * 100

            with col:

                st.markdown(
                    f"""
                    <div class="movie-card">

                        <div class="movie-rank">
                            TOP PICK / {idx + 1:02d}
                        </div>

                        <div class="movie-title">
                            {escape(movie["Title"])}
                        </div>

                        <div class="movie-meta">
                            {escape(str(movie["Year"]))}
                            &nbsp; · &nbsp;
                            {escape(movie["Genres"])}
                        </div>

                        <div class="movie-score-row">

                            <div class="movie-score-label">
                                Predicted Rating
                            </div>

                            <div class="movie-score">
                                {movie["Score"]:.2f} / 5
                            </div>

                        </div>

                        <div class="score-track">
                            <div class="score-fill"
                                style="width: {score_percent}%;">
                            </div>
                        </div>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

else:

    st.info(
        "No matching unwatched movies found. "
        "Try changing your genre or title search."
    )


# =========================================================
# WATCH HISTORY
# =========================================================

st.write("")
st.markdown('<div class="hero-line"></div>', unsafe_allow_html=True)

st.markdown(
    '<div class="section-kicker">YOUR COLLECTION</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-heading">Watch History</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'A sample of movies previously recorded for this user.'
    '</div>',
    unsafe_allow_html=True
)

history_rows = []

# Sorting makes the displayed sample consistent between reruns.
sorted_watched = sorted(
    watched_set,
    key=lambda m: str(
        movie_lookup.get(m, {}).get("clean_title", "")
    ).casefold()
)

for m in sorted_watched[:20]:

    if m not in movie_lookup:
        continue

    info = movie_lookup[m]

    release_year = info.get("release_year")

    year = (
        int(release_year)
        if pd.notnull(release_year)
        else None
    )

    history_rows.append({
        "Movie Title": info["clean_title"],
        "Year": year,
        "Genres": str(info["genres"]).replace("|", " · ")
    })


if history_rows:

    hist_df = pd.DataFrame(history_rows)

    st.dataframe(
        hist_df,
        use_container_width=True,
        hide_index=True,
        height=min(400, 45 + len(hist_df) * 38),
        column_config={
            "Movie Title": st.column_config.TextColumn(
                "Movie Title",
                width="large"
            ),
            "Year": st.column_config.NumberColumn(
                "Release Year",
                format="%d",
                width="small"
            ),
            "Genres": st.column_config.TextColumn(
                "Genres",
                width="large"
            )
        }
    )

    st.caption(
        f"Showing {len(history_rows)} of "
        f"{len(watched_set):,} recorded movies."
    )

else:

    st.info("No watch history is available for this user.")


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        CINEMATCH · POWERED BY MACHINE LEARNING<br>
        PERSONALIZED DISCOVERY THROUGH COLLABORATIVE FILTERING
    </div>
    """,
    unsafe_allow_html=True
)
