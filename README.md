# CineMatch — Netflix Movie Recommendation Engine (TruncatedSVD)

An end-to-end Collaborative Filtering movie recommendation system trained on the **Netflix Prize Dataset** (24M+ rating logs) and deployed as an interactive web application using **Streamlit**.

**Live Demo:** `<YOUR_STREAMLIT_APP_URL>`

---

## Overview

CineMatch predicts personalized user ratings for unwatched movies using **Matrix Factorization (`TruncatedSVD`)** with user mean-centering. To make real-time cloud inference fast and lightweight without exceeding free-tier RAM limits, the trained latent factor matrices and metadata are compressed into **11.2 MB** of static artifacts (`svd_artifacts.joblib`, `movies_meta.parquet`, `user_watched.joblib`).

---

## Architecture & Pipeline

1. **Memory-Safe Streaming Ingestion:** Parses raw unstructured `ID:` block logs (`combined_data_1.txt`) via streaming Python generators and downcasts numeric columns (`int32`, `int8`) to prevent out-of-memory crashes.
2. **Data Cleaning & Merging:** Normalizes movie IDs, extracts release years from titles, and joins rating records with movie genre metadata.
3. **Exploratory Data Analysis (EDA):** Analyzes rating distributions, yearly viewer growth, most-rated movies, and genre-wise engagement patterns.
4. **Sparse Matrix Factorization (`TruncatedSVD`):**
   - Constructs a `scipy.sparse` CSR matrix of user-movie ratings.
   - Applies user mean-centering to remove individual rating bias before decomposing into **50 latent factors**.
   - Evaluates unseen test-split predictions using **RMSE** (`<YOUR_RMSE>`) and **MAE** (`<YOUR_MAE>`).
5. **Interactive Web Application (`app.py`):**
   - Select any user profile to inspect their historical average rating and watch history.
   - Filter top recommendations dynamically across multiple genres and search titles in real time.
   - Inspect per-movie predicted rating bars and latent factor explanations.

---

## Repository Structure

```text
netflix-svd-recommender/
├── app.py                   # Responsive Streamlit web application (CineMatch UI)
├── svd_artifacts.joblib     # Compressed user/movie latent factors, user means & ID maps (9.5 MB)
├── user_watched.joblib      # Per-user watch history lookup dictionary (1.7 MB)
├── movies_meta.parquet      # Active catalog titles, release years & genres (41 KB)
├── requirements.txt         # Python dependencies for Streamlit Community Cloud
└── README.md                # Project documentation
