import streamlit as st
import os
import re
from PIL import Image
from embeddings.clip_embedder import CLIPEmbedder
from faiss_index import FAISSIndex

FRAMES_DIR = "frames"
INDEX_DIR = "index_data"
VIDEO_PATH = "data/video.mp4"


# 🔥 Convert frame → timestamp + seconds
def get_timestamp_from_frame(frame_path, fps=1):
    filename = os.path.basename(frame_path)
    frame_num = int(filename.split("_")[1].split(".")[0])

    seconds = int(frame_num / fps)

    mins = seconds // 60
    secs = seconds % 60

    return f"{mins:02d}:{secs:02d}", seconds


# 🔥 Extract time range from query
def extract_time_range(query):
    pattern = r"between (\d{2}:\d{2}) and (\d{2}:\d{2})"
    match = re.search(pattern, query)

    if match:
        start, end = match.groups()

        def to_seconds(t):
            m, s = map(int, t.split(":"))
            return m * 60 + s

        return to_seconds(start), to_seconds(end)

    return None


# 🔍 Load system
@st.cache_resource
def load_system():
    embedder = CLIPEmbedder()
    index = FAISSIndex(dim=512)
    index.load(INDEX_DIR)
    return embedder, index


# 🎨 UI
st.set_page_config(page_title="Video Search Engine", layout="wide")

st.title("🎥 Video Semantic Search")
st.write("Search inside a video using natural language")

query = st.text_input("Enter your search query:")

if query:
    embedder, index = load_system()

    query_vector = embedder.embed_text(query)
    results = index.search(query_vector, k=10)  # get more for filtering

    # 🔥 Apply temporal filtering
    time_range = extract_time_range(query)
    filtered_results = []

    for r in results:
        path = r["meta"]["frame"]
        _, seconds = get_timestamp_from_frame(path)

        if time_range:
            start, end = time_range
            if not (start <= seconds <= end):
                continue

        filtered_results.append(r)

    results = filtered_results[:5]  # final top 5

    st.subheader("Top Results")

    if "play_time" not in st.session_state:
        st.session_state.play_time = None

    cols = st.columns(5)

    for i, r in enumerate(results):
        path = r["meta"]["frame"]
        score = r["score"]

        timestamp_str, seconds = get_timestamp_from_frame(path)

        img = Image.open(path)

        with cols[i]:
            st.image(img, caption=f"{timestamp_str} | Score: {score:.3f}")

            if st.button(f"▶ Play {i}", key=i):
                st.session_state.play_time = seconds

    # 🎬 Video playback
    if st.session_state.play_time is not None:
        st.subheader(f"Playing from {st.session_state.play_time} sec")
        st.video(VIDEO_PATH, start_time=st.session_state.play_time)