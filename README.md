# 🚀 -Light-weight-ASR-with-diarization-Using-Large-language-models

A cutting-edge, hybrid architecture server that provides blazing-fast Speech-to-Text (STT) and accurate Speaker Diarization. It combines the raw speed of **Groq's Cloud LPU hardware** for instant transcription with the accuracy of local **Pyannote Neural Networks** for speaker identification.

It features a sleek, dark-mode web interface with real-time progress updates and built-in WebSocket support for live audio streaming.

---

## ✨ Features

- **⚡ Instant Transcription:** Uses Groq's `whisper-large-v3-turbo` API to transcribe audio files in seconds instead of minutes.
- **🗣️ Accurate Diarization:** Uses local Pyannote models to accurately identify speakers and attach their names to the transcript.
- **🎙️ Live WebSocket Streaming:** Stream audio directly from your browser microphone for real-time transcription.
- **🎨 Premium UI:** Beautiful, glassmorphism-inspired web interface with drag-and-drop support and granular polling.

## 🏗️ Architecture

This project uses a hybrid cloud/local approach to solve the speed bottleneck of traditional ML pipelines:
1. **Transcription (Cloud):** The audio file is instantly processed by Groq.
2. **Diarization (Local):** The server analyzes the audio locally using Pyannote to map speaker turns to the timestamps provided by Groq.

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+
- A [Groq API Key](https://console.groq.com/) for transcription.
- A [HuggingFace Token](https://huggingface.co/) for Pyannote diarization models. (Make sure you accept the user conditions for `pyannote/speaker-diarization-3.1` on HuggingFace).

### 2. Installation

Clone the repository and set up a virtual environment:

```bash
git clone https://github.com/yourusername/lightning-stt.git
cd lightning-stt
python -m venv venv
source venv/bin/activate  # On Windows use: .\venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install fastapi uvicorn python-multipart python-dotenv groq whisperx websockets
```

*(Note: Pyannote is installed as a dependency of `whisperx`)*

### 3. Environment Variables

Create a `.env` file in the root directory of the project and add your API keys:

```env
HF_TOKEN=your_huggingface_token_here
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Running the Server

Start the FastAPI server using Uvicorn:

```bash
cd app
uvicorn main:app --reload --port 8888
```

Your server will be live at: **http://localhost:8888**

## 💻 Web Interface

- **Batch Upload:** Open the root URL, drag and drop an audio file (mp3, wav, etc.), and watch the server process it in real-time.
- **Live Transcription:** Click the "Try Live Transcription" button to test the real-time WebSocket connection using your microphone.

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

## 📝 License
This project is [MIT](LICENSE) licensed.
