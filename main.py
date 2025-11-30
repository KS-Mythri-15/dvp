import pandas as pd
import numpy as np
from eda import (
    show_popularity_distribution,
    show_genre_analysis,
    show_feature_correlation,
    scatter_duration_popularity,
    avg_features_by_genre,
    top_artists_by_popularity,
    popularity_vs_energy
)

df = pd.read_csv("spotify_tracks.csv")
df.columns = df.columns.str.strip()

# Create 'track_genre' from 'artist_genres' if missing
if 'track_genre' not in df.columns:
    df['track_genre'] = df['artist_genres'].fillna('unknown').apply(lambda x: str(x).split(',')[0].strip())

# Convert duration to minutes
df['track_duration_min'] = df['duration_ms'].fillna(0) / 60000

# Ensure artist_name exists
if 'artist_name' not in df.columns:
    df['artist_name'] = df['artists']

df_global = df.copy()

print("========== Dataset Info ==========")
print(f"Shape: {df_global.shape}")
print(f"Columns: {df_global.columns.tolist()}")
print("\nSample Data:\n", df_global.head())

print("\n========== Quick Statistics ==========")
numeric_cols = ['popularity', 'track_duration_min']
numeric_df = df_global[numeric_cols].fillna(0)
print(numeric_df.describe())

popularity_array = df_global['popularity'].fillna(0).to_numpy()
print(f"\nMaximum Popularity: {popularity_array.max()}")
print(f"Average Popularity: {popularity_array.mean():.2f}")
print(f"Median Popularity: {np.median(popularity_array)}")

print("\n========== Visualizations ==========")
show_popularity_distribution(df_global)
top_artists_by_popularity(df_global)
show_genre_analysis(df_global)
show_feature_correlation(df_global)
scatter_duration_popularity(df_global)
avg_features_by_genre(df_global)
popularity_vs_energy(df_global)
