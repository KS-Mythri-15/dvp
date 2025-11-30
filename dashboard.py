# dashboard_from_eda.py
# Place this file next to:
#   - spotify_tracks.csv
#   - eda.py (your provided EDA functions)
#   - images/ (folder with screenshots)
# Run:
#   pip install streamlit pandas numpy matplotlib seaborn pillow scikit-learn plotly
#   streamlit run dashboard_from_eda.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import io
import os

# Attempt import of your EDA functions
try:
    from eda import (
        show_popularity_distribution,
        top_artists_by_popularity,
        show_genre_analysis,
        show_feature_correlation,
        scatter_duration_popularity,
        avg_features_by_genre,
        popularity_vs_energy
    )
    EDA_OK = True
except Exception as e:
    EDA_OK = False
    EDA_IMPORT_ERROR = str(e)

st.set_page_config(page_title="Spotify — EDA Dashboard", layout="wide")
st.title("Spotify Project — EDA Dashboard (All outputs)")

# -------------------------
# Helper: load dataset (same logic you used)
# -------------------------
@st.cache_data
def load_data(path="spotify_tracks.csv"):
    df = pd.read_csv(path)
    # strip column names
    df.columns = df.columns.str.strip()
    # create track_genre from artist_genres if not present
    if 'track_genre' not in df.columns:
        if 'artist_genres' in df.columns:
            df['track_genre'] = df['artist_genres'].fillna('unknown').apply(lambda x: str(x).split(',')[0].strip())
        else:
            df['track_genre'] = 'unknown'
    # convert duration_ms to minutes if exists
    if 'duration_ms' in df.columns:
        df['track_duration_min'] = pd.to_numeric(df['duration_ms'], errors='coerce').fillna(0) / 60000
    else:
        df['track_duration_min'] = np.nan
    # ensure artist_name exists
    if 'artist_name' not in df.columns:
        if 'artists' in df.columns:
            df['artist_name'] = df['artists']
        else:
            df['artist_name'] = 'unknown'
    return df

DATA_PATH = "spotify_tracks.csv"
if not Path(DATA_PATH).exists():
    st.error(f"{DATA_PATH} not found. Put spotify_tracks.csv in the same folder and re-run.")
    st.stop()

df = load_data(DATA_PATH)
st.sidebar.header("Controls")
min_pop = int(np.nanmin(df["popularity"])) if "popularity" in df.columns else 0
max_pop = int(np.nanmax(df["popularity"])) if "popularity" in df.columns else 100
pop_range = st.sidebar.slider("Popularity range", min_value=min_pop, max_value=max_pop, value=(min_pop, max_pop))
genres = df['track_genre'].dropna().unique().tolist() if 'track_genre' in df.columns else []
chosen_genres = st.sidebar.multiselect("Filter genres (optional)", options=sorted(genres), default=sorted(genres)[:6])

# apply filters
filtered = df.copy()
if 'popularity' in filtered.columns:
    filtered = filtered[(filtered['popularity'] >= pop_range[0]) & (filtered['popularity'] <= pop_range[1])]
if chosen_genres:
    filtered = filtered[filtered['track_genre'].isin(chosen_genres)]

# -------------------------
# Top: dataset preview & quick stats (mirrors your main.py prints)
# -------------------------
st.header("Dataset preview & quick stats")
left, right = st.columns([2,1])
with left:
    st.subheader("First 8 rows (dataset preview)")
    st.dataframe(filtered.head(8), use_container_width=True)
with right:
    st.subheader("Quick statistics")
    num_cols = []
    for c in ['popularity', 'track_duration_min']:
        if c in filtered.columns:
            num_cols.append(c)
    if num_cols:
        st.table(filtered[num_cols].describe().T)
    st.write("Rows (after filters):", filtered.shape[0])
    st.write("Columns:", filtered.shape[1])

# show info() text
buf = io.StringIO()
filtered.info(buf=buf)
st.text(buf.getvalue())

if 'popularity' in filtered.columns:
    pop_arr = filtered['popularity'].fillna(0).to_numpy()
    st.markdown(f"- **Max popularity:** {int(pop_arr.max())}")
    st.markdown(f"- **Avg popularity:** {pop_arr.mean():.2f}")
    st.markdown(f"- **Median popularity:** {int(np.median(pop_arr))}")

st.markdown("---")

# -------------------------
# Function runner that captures matplotlib figures created by functions
# -------------------------
def run_and_capture_plots(func, df_arg):
    """
    Run func(df_arg). If it returns a Plotly object, display it.
    Otherwise capture any new matplotlib figures created while calling the function.
    """
    # record existing figures
    before = plt.get_fignums()
    result = None
    try:
        result = func(df_arg)
    except Exception as e:
        st.error(f"Error when running {func.__name__}: {e}")
        return

    # If function returned a Plotly figure, display it directly
    try:
        import plotly.graph_objs as go
        if isinstance(result, go.Figure):
            st.plotly_chart(result, use_container_width=True)
            return
    except Exception:
        pass

    # capture new matplotlib figures created
    after = plt.get_fignums()
    new = [f for f in after if f not in before]
    if new:
        for fnum in new:
            fig = plt.figure(fnum)
            st.pyplot(fig)
            plt.close(fig)
    else:
        # fallback: try current figure
        fig = plt.gcf()
        if fig and fig.axes:
            st.pyplot(fig)
            plt.close(fig)
        else:
            # no figure captured — perhaps function printed tables or returned data
            if isinstance(result, pd.DataFrame):
                st.dataframe(result)
            elif isinstance(result, (list, tuple)) and len(result)>0 and isinstance(result[0], pd.DataFrame):
                st.dataframe(result[0])
            else:
                st.success(f"Ran {func.__name__} — no explicit figure returned or captured.")

# -------------------------
# Main EDA section: call functions in the same order as your main.py
# -------------------------
st.header("EDA Visualizations (from eda.py)")

if not EDA_OK:
    st.error("Could not import your EDA functions. Import error:\n" + EDA_IMPORT_ERROR)
else:
    # 1 Popularity distribution
    st.subheader("1) Popularity distribution")
    run_and_capture_plots(show_popularity_distribution, filtered)

    # 2 Top artists by popularity
    st.subheader("2) Top artists by average popularity")
    run_and_capture_plots(top_artists_by_popularity, filtered)

    # 3 Genre analysis (top genres)
    st.subheader("3) Genre analysis (top genres)")
    run_and_capture_plots(show_genre_analysis, filtered)

    # 4 Feature correlation
    st.subheader("4) Feature correlation")
    run_and_capture_plots(show_feature_correlation, filtered)

    # 5 Duration vs popularity scatter
    st.subheader("5) Duration vs Popularity (scatter)")
    run_and_capture_plots(scatter_duration_popularity, filtered)

    # 6 Average features by genre
    st.subheader("6) Average features by top genres")
    run_and_capture_plots(avg_features_by_genre, filtered)

    # 7 Popularity vs energy
    st.subheader("7) Popularity vs Energy")
    run_and_capture_plots(popularity_vs_energy, filtered)

st.markdown("---")
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

images_dir = Path("images")

# auto-create images/ folder and add placeholder if empty
if not images_dir.exists():
    images_dir.mkdir(parents=True, exist_ok=True)
    try:
        # create a simple placeholder image
        placeholder = Image.new("RGB", (800, 450), color=(240,240,240))
        draw = ImageDraw.Draw(placeholder)
        text = "Add your images to the images/ folder"
        # optional: use a default PIL font
        try:
            font = ImageFont.truetype("arial.ttf", 24)
        except Exception:
            font = ImageFont.load_default()
        w, h = draw.textsize(text, font=font)
        draw.text(((800-w)/2, (450-h)/2), text, fill=(40,40,40), font=font)
        placeholder_path = images_dir / "placeholder_add_images.png"
        placeholder.save(placeholder_path)
    except Exception:
        # if PIL fails for any reason, ignore — folder is still created
        pass

# -------------------------
# Images section: display all images and group by keywords
# -------------------------
st.header("Project images (images/ folder) — gallery & grouped")
images_dir = Path("images")
if not images_dir.exists():
    st.info("No images/ folder found. Create images/ and add your screenshots and album art.")
else:
    image_files = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in [".png",".jpg",".jpeg",".gif"]])
    if not image_files:
        st.info("images/ folder is empty.")
    else:
        st.subheader("Gallery")
        cols = st.columns(3)
        for i, p in enumerate(image_files):
            try:
                img = Image.open(p)
                cols[i % 3].image(img, caption=p.name, use_column_width=True)
            except Exception as e:
                cols[i % 3].write(f"Cannot open {p.name}: {e}")

        # group images by filename keywords (best-effort)
        def guess_section(fn):
            n = fn.lower()
            if any(k in n for k in ['popularity','hist','distribution']): return 'popularity'
            if any(k in n for k in ['energy','dance','danceability','scatter']): return 'scatter'
            if any(k in n for k in ['heat','corr','correlation']): return 'heatmap'
            if any(k in n for k in ['genre','genres','top_gen']): return 'genres'
            if any(k in n for k in ['tempo','bpm']): return 'tempo'
            if any(k in n for k in ['duration','length']): return 'duration'
            return 'misc'

        grouped = {}
        for p in image_files:
            grouped.setdefault(guess_section(p.name), []).append(p)

        for sec, files in grouped.items():
            st.markdown(f"**{sec.upper()}**")
            row_cols = st.columns(min(4, len(files)))
            for i, f in enumerate(files):
                try:
                    im = Image.open(f)
                    row_cols[i % len(row_cols)].image(im, caption=f.name, use_column_width=True)
                except Exception as e:
                    row_cols[i % len(row_cols)].write(f"{f.name} error: {e}")

st.markdown("---")

# -------------------------
# Final: downloads, top tables, credits
# -------------------------
st.header("Final outputs & export")
if 'artist_name' in df.columns:
    st.subheader("Top 10 artists by track count")
    vc = df['artist_name'].value_counts().head(10).reset_index()
vc.columns = ['artist', 'count']   # set exact column names (no duplicates)
st.table(vc)

st.download_button("Download full CSV", data=df.to_csv(index=False), file_name="spotify_full.csv", mime="text/csv")

st.caption("Built with Python · Pandas · Streamlit · Your EDA functions (eda.py)")
