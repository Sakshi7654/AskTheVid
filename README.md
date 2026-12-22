# 🎬 AskTheVid

Chat with any YouTube video. Ask a question in Chrome's side panel and get an answer from the video's transcript, with timestamps you can click to jump to that moment.

## ✨ Features

- Ask questions about the video you're watching
- Follow-up questions ("explain that more")
- Clickable timestamps
- Hybrid search: meaning (embeddings) + keywords (BM25)
- Backup model if the main one fails
- Neon side panel with quick-question buttons

## 🧠 How it works

```
Chrome side panel  →  FastAPI server  →  Gemini
```

1. The extension sends the video ID and your question to the server.
2. The server fetches the transcript and splits it into chunks (only the first time).
3. Chunks are embedded and saved in Chroma.
4. A follow-up question is rewritten so it makes sense on its own.
5. Semantic search (MMR) and BM25 each find relevant chunks.
6. Reciprocal Rank Fusion merges the two lists.
7. Gemini answers using only those chunks.

## 🛠️ Tech stack

Python, FastAPI, LangChain, Chroma, BM25, Google Gemini, JavaScript (Chrome Extension, Manifest V3)

## 📁 Project structure

```
youtube-chatbot/
├── backend/
│   ├── main.py          # RAG pipeline and /chat API
│   ├── .env             # your API key (never upload this)
│   └── chroma_db/       # created automatically
└── extension/
    ├── manifest.json    # extension settings and permissions
    ├── background.js    # opens the side panel
    ├── sidepanel.html   # layout
    ├── style.css        # design
    └── sidepanel.js     # chat logic
```

## 🚀 Setup

You need Python, Google Chrome and a Gemini API key from [Google AI Studio](https://aistudio.google.com).

### 1. Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac or Linux
pip install fastapi uvicorn python-dotenv youtube-transcript-api langchain-core langchain-community langchain-text-splitters langchain-google-genai langchain-chroma rank_bm25
```

Create `backend/.env`:

```
GOOGLE_API_KEY=your_key_here
```

Start the server and keep it running:

```bash
uvicorn main:app --reload
```

### 2. Extension

1. Open `chrome://extensions`
2. Turn on **Developer mode**
3. Click **Load unpacked** and select the `extension` folder
4. Open a YouTube video, click the VidVerse icon and ask away

## 🔌 API

`POST http://127.0.0.1:8000/chat`

```json
{ "video_id": "p6TfsCYWzaE", "question": "What is this video about?" }
```

Response:

```json
{ "answer": "..." }
```

## 🩹 Troubleshooting

| Problem | What to do |
|---|---|
| "Failed to fetch" in the panel | Check that the server is running |
| No captions / transcript error | Try a video with English or Hindi captions |
| `503 UNAVAILABLE` | The model is busy. Wait and retry |
| `429` | You've hit your API limit. Wait and retry |
| Changes to the extension don't show | Reload it in `chrome://extensions` and reopen the panel |

## ⚠️ Limitations

- Runs only on your own computer
- Needs a video with English or Hindi captions
- Reads the transcript only, so it can't see what's on screen
- Summaries may miss parts, since only a few chunks are retrieved
- Chat history is lost when the server restarts
