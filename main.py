import os
import json
import time
import re
from PIL import Image, ImageStat
from embeddings.clip_embedder import CLIPEmbedder
from faiss_index import FAISSIndex

FRAMES_DIR = "frames"
INDEX_DIR = "index_data"
RESULTS_FILE = "results.json"


# ✅ Detect bad frames (blank / solid color)
def is_bad_frame(image_path):
    img = Image.open(image_path).convert("L")
    stat = ImageStat.Stat(img)
    return stat.stddev[0] < 10


# ✅ Convert frame → timestamp + seconds
def get_timestamp_from_frame(frame_path, fps=1):
    filename = os.path.basename(frame_path)
    frame_num = int(filename.split("_")[1].split(".")[0])

    seconds = int(frame_num / fps)

    mins = seconds // 60
    secs = seconds % 60

    return f"{mins:02d}:{secs:02d}", seconds


# ✅ Extract time range from query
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


# ✅ Save results to JSON
def save_results(query, results):
    data = []

    for r in results:
        path = r["meta"]["frame"]
        score = r["score"]

        timestamp, seconds = get_timestamp_from_frame(path)

        data.append({
            "query": query,
            "frame": path,
            "timestamp": timestamp,
            "seconds": seconds,
            "score": float(score)
        })

    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "r") as f:
            existing = json.load(f)
    else:
        existing = []

    existing.extend(data)

    with open(RESULTS_FILE, "w") as f:
        json.dump(existing, f, indent=4)


def build_index():
    embedder = CLIPEmbedder()
    index = FAISSIndex(dim=512)

    print("Building index...")

    files = sorted(os.listdir(FRAMES_DIR))
    count = 0

    start_time = time.time()

    for file in files:
        frame_path = os.path.join(FRAMES_DIR, file)

        if is_bad_frame(frame_path):
            continue

        vector = embedder.embed_image(frame_path)

        if count == 0:
            print("Image vector shape:", vector.shape)

        index.add(vector, {"frame": frame_path})
        count += 1

    end_time = time.time()

    print(f"Indexed {count} useful frames")
    print(f"Indexing time: {(end_time - start_time):.2f} sec")
    print(f"Throughput: {count / (end_time - start_time):.2f} frames/sec")

    index.save(INDEX_DIR)
    print("Index built and saved!")


def query_system(query):
    embedder = CLIPEmbedder()
    index = FAISSIndex(dim=512)
    index.load(INDEX_DIR)

    start_time = time.time()

    query_vector = embedder.embed_text(query)
    results = index.search(query_vector, k=10)  # take more for filtering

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

    results = filtered_results[:5]  # return top 5 after filtering

    end_time = time.time()
    latency = (end_time - start_time) * 1000

    print(f"\nQuery latency: {latency:.2f} ms")

    print("\nTop Results:")

    for i, r in enumerate(results):
        path = r["meta"]["frame"]
        score = r["score"]

        timestamp, _ = get_timestamp_from_frame(path)

        print(f"{i+1}. [{timestamp}] Score: {score:.4f} | {path}")

        try:
            img = Image.open(path)
            img.show()
        except Exception as e:
            print("Could not open image:", e)

    # ✅ save filtered results
    save_results(query, results)


if __name__ == "__main__":

    if os.path.exists(INDEX_DIR):
        print("⚠️ Delete 'index_data' folder once to rebuild with clean frames.")

    if not os.path.exists(INDEX_DIR):
        build_index()
    else:
        print("Index already exists. Skipping build.")

    while True:
        query = input("\nEnter your search query (or type 'exit'): ")

        if query.lower() == "exit":
            print("Exiting...")
            break

        query_system(query)