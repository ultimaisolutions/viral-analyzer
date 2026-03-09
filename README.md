# Viral Analyzer

Scrape and download Instagram Reels from any public profile. Extracts video files along with full metadata (views, likes, comments, captions, duration, tags) and saves everything in an organized folder structure.

## How It Works

1. Opens a Chromium browser via Playwright and navigates to the target profile's Reels tab
2. Pauses for you to log in to Instagram manually (if needed)
3. Auto-scrolls the page to discover all reel URLs
4. Downloads each reel using yt-dlp with metadata extraction
5. Saves each reel in its own folder with the video file and a `metadata.json`

## Prerequisites

- **Python 3.11+**
- **Tesseract OCR** — [Download for Windows](https://github.com/UB-Mannheim/tesseract/wiki) and install to `C:\Program Files\Tesseract-OCR\`
- **Chromium for Playwright** — installed automatically (see setup below)

## Setup

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/Scripts/activate   # Windows (Git Bash)
# or
.venv\Scripts\activate          # Windows (CMD)

# Install dependencies
pip install -r requirements.txt

# Install Playwright browsers
playwright install chromium
```

## Usage

```bash
python extractor.py
```

You'll be prompted to enter an Instagram username. The script will:
- Open a browser window to that profile's Reels page
- Wait for you to log in (press Enter in the terminal when ready)
- Scroll through all reels and collect URLs
- Download each reel with a random delay between requests

### Output Structure

```
videos/<username>/
├── 1/
│   ├── 1.mp4
│   └── metadata.json
├── 2/
│   ├── 2.mp4
│   └── metadata.json
└── ...
```

### Metadata Example

```json
{
  "url": "https://www.instagram.com/reel/...",
  "views": 125000,
  "likes": 4200,
  "comments": 87,
  "caption": "Check this out!",
  "uploader": "username",
  "duration": 30,
  "thumbnail": "https://...",
  "tags": ["viral", "reels"],
  "id": "abc123",
  "filename": "1.mp4"
}
```

## Dependencies

| Package | Purpose |
|---------|---------|
| `playwright` | Browser automation for scraping reel URLs |
| `yt-dlp` | Video downloading and metadata extraction |
| `opencv-python` | Video processing |
| `pytesseract` | OCR text extraction |
| `instaloader` | Alternative Instagram scraping (experimental) |

## Notes

- The script uses random delays (1-7s) between actions to reduce the chance of rate limiting.
- Instagram login is required to access Reels pages. The script opens a visible browser for you to log in manually.
- Scrolling stops automatically after 10 consecutive scrolls with no new content found.
- Downloaded `.mp4` files and `metadata.json` are excluded from git via `.gitignore`.
