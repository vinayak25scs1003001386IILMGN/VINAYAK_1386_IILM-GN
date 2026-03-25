# 📄 Document Intelligence: AI PDF Summarizer

A desktop application that uses state-of-the-art NLP models to intelligently summarize long PDF documents — even those with tens of thousands of tokens — using a **recursive chunking strategy**.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![License](https://img.shields.io/badge/License-MIT-green)
![UI](https://img.shields.io/badge/UI-ttkbootstrap-informational)
![Model](https://img.shields.io/badge/Model-LED--Large--16384-orange)

---

## ✨ Features

- 🧠 **AI-Powered Summarization** using `allenai/led-large-16384` (falls back to `facebook/bart-large-cnn`)
- 📚 **Recursive Chunking** — handles documents of any length by summarizing iteratively
- 🖥️ **Modern GUI** built with `ttkbootstrap` (themed Tkinter)
- 📋 **Hybrid Output Format** — Executive Summary + Key Findings + Conclusion
- ⚡ **GPU Acceleration** — automatically uses CUDA if available
- 🔒 **Non-blocking UI** — summarization runs in a background thread

---

## 🖼️ Screenshot

> The app features a clean file picker, a live progress log, and a formatted summary panel.

---

## 🚀 Getting Started

### Prerequisites

- Python **3.8 or higher**
- `pip` package manager
- *(Optional)* NVIDIA GPU with CUDA for faster inference

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/pdf-summarizer.git
   cd pdf-summarizer
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

   > ⚠️ The first run will download the `led-large-16384` model (~1.6 GB). Ensure you have a stable internet connection and sufficient disk space.

3. **Run the application**
   ```bash
   python pdf_summarizer.py
   ```

---

## 🛠️ How It Works

```
PDF File
   │
   ▼
Extract Text (PyPDF2)
   │
   ▼
Tokenize Full Text
   │
   ├─── Fits in context window? ──► Final Summary Pass ──► Format Output
   │
   └─── Too long? ──► Split into Chunks ──► Summarize Each Chunk
                              │
                              └──► Combine Intermediate Summaries
                                         │
                                         └──► Repeat until fits ──► Final Summary
```

The app uses a **recursive map-reduce summarization** strategy:
1. The full PDF text is tokenized.
2. If it exceeds the model's context window (16,384 tokens for LED), it is split into overlapping chunks.
3. Each chunk is summarized individually.
4. The intermediate summaries are joined and fed back through the same process.
5. This repeats until the text fits in a single pass, producing the final summary.

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `torch` | Deep learning backend, GPU support |
| `transformers` | LED and BART model loading & inference |
| `pypdf2` | PDF text extraction |
| `ttkbootstrap` | Modern themed Tkinter GUI |
| `tk` | Base GUI framework |

Install all at once:
```bash
pip install -r requirements.txt
```

---

## ⚙️ Configuration

You can tweak these constants at the top of `pdf_summarizer.py`:

| Constant | Default | Description |
|---|---|---|
| `MODEL_NAME` | `allenai/led-large-16384` | Primary summarization model |
| `MAX_INPUT_LENGTH` | `16384` | Max tokens per model pass |
| `CHUNK_OVERLAP` | `512` | Token overlap between chunks (reduces context loss) |

---

## 🤖 Models Used

| Model | Context Window | Best For |
|---|---|---|
| `allenai/led-large-16384` *(default)* | 16,384 tokens | Long documents, research papers |
| `facebook/bart-large-cnn` *(fallback)* | 1,024 tokens | Shorter documents, news articles |

---

## 📝 Output Format

The final summary is structured as:

```
💡 EXECUTIVE SUMMARY:
<One-sentence overview of the document>

✅ KEY FINDINGS:
• <Finding 1>
• <Finding 2>
• ...

✨ CONCLUSION:
<Closing statement>
```

---

## 🧩 Project Structure

```
pdf-summarizer/
├── pdf_summarizer.py   # Main application (GUI + logic)
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## 🐛 Known Issues & Limitations

- Very large PDFs (100+ pages) may take several minutes depending on hardware.
- Scanned PDFs without embedded text will not extract correctly (OCR not included).
- The LED model requires ~4 GB of RAM (or VRAM for GPU inference).

---

## 🤝 Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request for:
- OCR support for scanned PDFs
- Additional output themes
- Support for `.docx` or `.txt` files
- Progress bar integration

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
