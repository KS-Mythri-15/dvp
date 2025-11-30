import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12,7)

def show_popularity_distribution(df):
    data = df['popularity'].fillna(0).to_numpy()
    bins = np.arange(0, 101, 5)
    plt.figure()
    sns.histplot(data, bins=bins, kde=True, color='skyblue', edgecolor='black')
    plt.title("Track Popularity Distribution", fontsize=16)
    plt.xlabel("Popularity (0-100)", fontsize=12)
    plt.ylabel("Number of Tracks", fontsize=12)
    plt.show()

def top_artists_by_popularity(df):
    df['artist'] = df['artists'].fillna('Unknown').apply(lambda x: str(x).split(';')[0])
    top_artists = df.groupby('artist')['popularity'].mean().sort_values(ascending=False).head(10)

    plt.figure(figsize=(10,6))
    sns.barplot(x=top_artists.values, y=top_artists.index, palette='magma')
    plt.title("Top 10 Artists by Average Popularity", fontsize=16)
    plt.xlabel("Average Popularity", fontsize=12)
    plt.ylabel("Artist", fontsize=12)
    for i,v in enumerate(top_artists.values):
        plt.text(v+1, i, f"{v:.1f}", color='black', va='center', fontsize=10)
    plt.show()

def show_genre_analysis(df):
    genre_popularity = df.groupby('track_genre')['popularity'].sum().sort_values(ascending=False).head(5)
    plt.figure()
    sns.barplot(x=genre_popularity.values, y=genre_popularity.index, palette="coolwarm")
    plt.title("Top 5 Genres by Total Popularity", fontsize=16)
    plt.xlabel("Total Popularity", fontsize=12)
    plt.ylabel("Genre", fontsize=12)
    for i, v in enumerate(genre_popularity.values):
        plt.text(v + 5, i, str(int(v)), color='black', va='center', fontsize=10)
    plt.show()

def show_feature_correlation(df):
    numeric_cols = ['popularity', 'duration_ms']
    corr = df[numeric_cols].fillna(0).corr()
    plt.figure()
    sns.heatmap(corr, annot=True, cmap='YlGnBu', linewidths=0.5, fmt=".2f")
    plt.title("Correlation Between Features", fontsize=16)
    plt.show()

def scatter_duration_popularity(df):
    x = df['duration_ms'].fillna(0)/60000
    y = df['popularity'].fillna(0)
    genres = df['track_genre'].fillna('unknown').tolist()
    plt.figure()
    sns.scatterplot(x=x, y=y, hue=genres, palette='tab10', alpha=0.7)
    plt.axvline(np.mean(x), color='red', linestyle='--', ymax=0.95, label=f'Mean Duration ≈ {int(np.mean(x))} min')
    plt.title("Track Duration vs Popularity", fontsize=16)
    plt.xlabel("Duration (minutes)", fontsize=12)
    plt.ylabel("Popularity (0-100)", fontsize=12)
    plt.legend(bbox_to_anchor=(1.05,1), loc=2)
    plt.show()

def avg_features_by_genre(df):
    top_genres = df.groupby('track_genre')['popularity'].mean().sort_values(ascending=False).head(5).index
    subset = df[df['track_genre'].isin(top_genres)]
    avg_features = subset[['popularity','duration_ms']].fillna(0).groupby(subset['track_genre']).mean()
    avg_features.plot(kind='bar', colormap='viridis', figsize=(10,6))
    plt.title("Average Features by Top Genres", fontsize=16)
    plt.ylabel("Average Value", fontsize=12)
    plt.xticks(rotation=0)
    plt.show()

def popularity_vs_energy(df):
    if 'energy' in df.columns:
        x = df['energy'].fillna(0)
        y = df['popularity'].fillna(0)
        plt.figure()
        sns.scatterplot(x=x, y=y, alpha=0.5, color='green')
        plt.title("Popularity vs Energy", fontsize=16)
        plt.xlabel("Energy (0-1)", fontsize=12)
        plt.ylabel("Popularity (0-100)", fontsize=12)
        plt.show()
