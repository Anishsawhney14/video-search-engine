# Intelligent Video Search Engine
Run Streamlit UI using: streamlit run app/streamlit_app.py
## Project Overview

This project is an end-to-end system that allows users to search inside a video using natural language queries. Instead of manually scrolling through long videos, the system retrieves the most relevant moments based on the meaning of the query.

The system processes a video offline by extracting frames, generating embeddings using a vision-language model (CLIP), and storing them in a FAISS index. At query time, the user enters a natural language query such as "person walking", "people talking", or "person between 00:10 and 00:30". The system returns the most relevant frames along with timestamps and allows direct playback from that moment.

---

## Setup & Installation

Clone the repository:
git clone https://github.com/Anishsawhney14/video-search-engine.git
cd video-search-engine

Create a virtual environment (recommended):
python -m venv venv

Activate it:
Windows → venv\Scripts\activate  
Mac/Linux → source venv/bin/activate

Install dependencies:
pip install -r requirements.txt

Add your input video:
Place the video file inside → data/video.mp4

Extract frames (if not already done):
python ingestion/video_ingestor.py

Build index (one-time step):
python main.py

Run the UI:
python -m streamlit run app/streamlit_app.py

Open the link shown in terminal (usually http://localhost:8501)

---

## Architecture Overview

Video → Frame Extraction → Frame Filtering → CLIP Embedding → FAISS Index → Query Encoding → Retrieval → UI Display

The video is first converted into frames using a sampling strategy. Low-quality frames are removed using variance-based filtering. Each frame is converted into an embedding using CLIP. These embeddings are stored in a FAISS index. When a query is given, it is converted into an embedding and matched against stored vectors to retrieve the most relevant frames. The results are displayed with timestamps and video playback support.

---

## Design Decisions

Frame Sampling: Used 1 FPS sampling to reduce redundancy and computation.

Frame Filtering: Removed blank or low-information frames using pixel variance to improve search quality.

Embedding Model: Used CLIP (ViT-B/32) because it allows matching between text and images in the same embedding space.

Vector Index: Used FAISS for efficient similarity search. It is lightweight and works well on CPU.

Temporal Filtering: Implemented support for queries like "person between 00:10 and 00:30" by parsing the query and filtering results based on timestamps.

---

## Features Implemented

- Natural language video search  
- CLIP-based semantic embeddings  
- FAISS-based fast retrieval  
- Timestamp-based results  
- Video playback from selected timestamp  
- Frame filtering for noise removal  
- Temporal filtering in queries  
- Streamlit-based UI  
- Results stored in results.json  

---

## Benchmark Results

Indexing time: ~X seconds  
Frames indexed: ~X  
Throughput: ~X frames/sec  
Query latency: ~X ms  
Hardware: CPU (no GPU used)  

---

## Output

Results are stored in results.json.

Each entry contains:
- query  
- frame path  
- timestamp  
- seconds  
- score  

Example:
[
  {
    "query": "person",
    "frame": "frames/frame_00120.jpg",
    "timestamp": "02:00",
    "seconds": 120,
    "score": 0.87
  }
]

---

## Known Limitations

- Works at frame level, no temporal context  
- Does not handle complex relational queries  
- No re-ranking step  
- Simple time parsing format  
- Performance may drop for very large videos  

---

## What I Explored Beyond Requirements

- Added frame filtering to improve results  
- Implemented temporal query support  
- Built a Streamlit UI for interaction  
- Enabled video playback from timestamps  

---

## Future Improvements

- Temporal sequence modeling  
- Re-ranking using advanced models  
- Scene detection-based sampling  
- Better UI and interaction  
- Evaluation metrics (Precision@K)  

---

## Project Structure

video_search_engine/
│── main.py  
├── embeddings/  
├── ingestion/  
├── index/  
├── app/  
├── frames/  
├── data/  
├── index_data/  
├── results.json  
└── README.md  

---

## Demo Video

Link: https://drive.google.com/file/d/1t656QuK_0fRMUMNbfUFHmSRHJngpozWg/view?usp=sharing

---

## Submission Checklist

- GitHub repository (public)  
- README.md  
- results.json  
- Benchmark section  
- Demo video (compulsory)  

---

## Final Notes

This project demonstrates how vision-language models and vector search can be combined to build a practical and efficient video search system. The focus was on building a complete pipeline that is simple, efficient, and easy to extend.