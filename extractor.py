import argparse
import os
import sys
import json
import time
import random
import logging

import requests
from dotenv import load_dotenv
from elevenlabs import ElevenLabs

from detector import analyze_reel, analyze_all_reels
from amazon_searcher import search_reel_products, search_all_reels

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_config(transcribe: bool = True, detect: bool = False, search: bool = False) -> dict:
    """Load and validate API keys from .env file."""
    load_dotenv()
    sc_key = os.getenv("SCRAPECREATORS_API_KEY", "").strip()
    el_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not sc_key:
        logger.error("SCRAPECREATORS_API_KEY is missing. Add it to your .env file.")
        sys.exit(1)
    if transcribe and not el_key:
        logger.error("ELEVENLABS_API_KEY is missing. Add it to your .env file (or disable transcription).")
        sys.exit(1)
    if (detect or search) and not gemini_key:
        logger.error("GEMINI_API_KEY is missing. Add it to your .env file (or use --no-detect / --no-search).")
        sys.exit(1)

    return {"sc_key": sc_key, "el_key": el_key, "gemini_key": gemini_key}


def fetch_reels_page(api_key: str, username: str, max_id: str | None = None) -> dict:
    """Fetch a single page of reels from Scrape Creators API."""
    url = "https://api.scrapecreators.com/v1/instagram/user/reels"
    headers = {"x-api-key": api_key}
    params = {"handle": username}
    if max_id is not None:
        params["max_id"] = max_id

    response = requests.get(url, headers=headers, params=params, timeout=30)

    if response.status_code == 429:
        logger.warning("Rate limited. Waiting 60s before retrying...")
        time.sleep(60)
        response = requests.get(url, headers=headers, params=params, timeout=30)

    response.raise_for_status()
    return response.json()


def fetch_all_reels(api_key: str, username: str, max_reels: int | None = None) -> list[dict]:
    """Fetch all reels via paginated API calls. Stops early if max_reels is set."""
    all_items = []
    max_id = None

    while True:
        logger.info(f"Fetching reels page (max_id={max_id})...")
        data = fetch_reels_page(api_key, username, max_id)

        items = data.get("items", [])
        all_items.extend(items)
        logger.info(f"Got {len(items)} reels (total: {len(all_items)})")

        if max_reels is not None and len(all_items) >= max_reels:
            all_items = all_items[:max_reels]
            logger.info(f"Reached max_reels limit ({max_reels}). Stopping pagination.")
            break

        paging = data.get("paging_info", {})
        if not paging.get("more_available", False):
            break

        max_id = paging.get("max_id")
        if max_id is None:
            break

        time.sleep(1)

    return all_items


def extract_reel_metadata(item: dict) -> dict:
    """Extract relevant metadata from a reel API item."""
    media = item.get("media", item)

    video_versions = media.get("video_versions", [])
    video_url = video_versions[0]["url"] if video_versions else None

    caption_obj = media.get("caption")
    caption_text = caption_obj.get("text", "") if isinstance(caption_obj, dict) else (caption_obj or "")

    user = media.get("user", {})

    return {
        "url": f"https://www.instagram.com/reel/{media.get('code', '')}/",
        "code": media.get("code", ""),
        "video_url": video_url,
        "play_count": media.get("play_count"),
        "like_count": media.get("like_count", 0),
        "comment_count": media.get("comment_count", 0),
        "video_duration": media.get("video_duration"),
        "caption": caption_text,
        "username": user.get("username", ""),
    }


def download_video(video_url: str, output_path: str) -> str:
    """Download video from URL to output_path. Skips if file already exists."""
    if os.path.exists(output_path):
        logger.info(f"Already exists, skipping: {output_path}")
        return output_path

    response = requests.get(video_url, stream=True, timeout=120)
    response.raise_for_status()

    with open(output_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

    logger.info(f"Downloaded: {output_path}")
    return output_path


def transcribe_video(api_key: str, video_path: str) -> str:
    """Transcribe video using ElevenLabs Scribe v2. Returns text or empty string on failure."""
    try:
        client = ElevenLabs(api_key=api_key)
        with open(video_path, "rb") as f:
            result = client.speech_to_text.convert(model_id="scribe_v2", file=f)
        return result.text
    except Exception as e:
        logger.warning(f"Transcription failed for {video_path}: {e}")
        return ""


def is_reel_complete(reel_dir: str, transcribe: bool) -> bool:
    """Check if a reel has already been fully processed."""
    video_exists = os.path.exists(os.path.join(reel_dir, "video.mp4"))
    metadata_exists = os.path.exists(os.path.join(reel_dir, "metadata.json"))
    transcript_exists = os.path.exists(os.path.join(reel_dir, "transcript.txt"))

    if transcribe:
        return video_exists and metadata_exists and transcript_exists
    return video_exists and metadata_exists


def process_reel(
    metadata: dict,
    output_folder: str,
    el_key: str,
    transcribe: bool = True,
    detect: bool = False,
    gemini_key: str = "",
    search: bool = False,
) -> None:
    """Download a single reel, optionally transcribe, detect products, and search Amazon."""
    code = metadata["code"]
    if not code:
        logger.warning("Reel has no code, skipping.")
        return

    reel_dir = os.path.join(output_folder, code)

    if is_reel_complete(reel_dir, transcribe):
        logger.info(f"Reel {code} already fully processed, skipping.")
        return

    os.makedirs(reel_dir, exist_ok=True)

    video_path = os.path.join(reel_dir, "video.mp4")
    metadata_path = os.path.join(reel_dir, "metadata.json")
    transcript_path = os.path.join(reel_dir, "transcript.txt")

    video_url = metadata.get("video_url")
    if not video_url:
        logger.warning(f"No video URL for reel {code}, skipping.")
        return

    try:
        download_video(video_url, video_path)
    except Exception as e:
        logger.error(f"Failed to download reel {code}: {e}")
        return

    if transcribe and not os.path.exists(transcript_path):
        transcript = transcribe_video(el_key, video_path)
        with open(transcript_path, "w", encoding="utf-8") as f:
            f.write(transcript)
    elif not transcribe:
        logger.info(f"Transcription disabled, skipping for {code}.")
    else:
        logger.info(f"Transcript already exists for {code}, skipping.")

    saved_metadata = {k: v for k, v in metadata.items() if k != "video_url"}
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(saved_metadata, f, indent=2, ensure_ascii=False)

    if detect and gemini_key:
        analyze_reel(reel_dir, gemini_key)

    if search and gemini_key:
        search_reel_products(reel_dir, gemini_key)


def scrape_and_download_all_reels(
    username: str,
    output_folder: str = "videos",
    max_reels: int | None = None,
    transcribe: bool = True,
    detect: bool = False,
    search: bool = False,
) -> None:
    """Main orchestrator: fetch all reels, download, optionally transcribe, detect, and search."""
    config = load_config(transcribe=transcribe, detect=detect, search=search)
    sc_key = config["sc_key"]
    el_key = config["el_key"]
    gemini_key = config["gemini_key"]

    user_folder = os.path.join(output_folder, username)
    os.makedirs(user_folder, exist_ok=True)

    opts = []
    if max_reels:
        opts.append(f"limit: {max_reels}")
    if not transcribe:
        opts.append("transcription: off")
    if detect:
        opts.append("detection: on")
    if search:
        opts.append("amazon search: on")
    opts_str = f" ({', '.join(opts)})" if opts else ""

    logger.info(f"Fetching reels for @{username}...{opts_str}")
    items = fetch_all_reels(sc_key, username, max_reels)
    logger.info(f"Found {len(items)} reels total.")

    for i, item in enumerate(items, start=1):
        metadata = extract_reel_metadata(item)
        logger.info(f"Processing reel {i}/{len(items)}: {metadata['code']}")
        process_reel(
            metadata, user_folder, el_key,
            transcribe=transcribe, detect=detect, gemini_key=gemini_key,
            search=search,
        )
        time.sleep(random.uniform(1, 3))

    logger.info("Done!")


def run_detection_only(username: str, output_folder: str = "videos") -> None:
    """Run product detection on existing downloaded reels (standalone mode)."""
    config = load_config(transcribe=False, detect=True)
    gemini_key = config["gemini_key"]

    user_folder = os.path.join(output_folder, username)
    if not os.path.isdir(user_folder):
        logger.error(f"No reels found for @{username} in {output_folder}/")
        sys.exit(1)

    analyze_all_reels(user_folder, gemini_key)


def run_search_only(username: str, output_folder: str = "videos") -> None:
    """Search Amazon for products in existing detected reels (standalone mode)."""
    config = load_config(transcribe=False, search=True)
    gemini_key = config["gemini_key"]

    user_folder = os.path.join(output_folder, username)
    if not os.path.isdir(user_folder):
        logger.error(f"No reels found for @{username} in {output_folder}/")
        sys.exit(1)

    search_all_reels(user_folder, gemini_key)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Instagram Reel scraper, downloader, and analyzer.")
    parser.add_argument("--username", "-u", help="Instagram username to scrape")
    parser.add_argument("--max-reels", "-m", type=int, default=None, help="Max reels to fetch")
    parser.add_argument("--no-transcribe", action="store_true", help="Skip transcription")
    parser.add_argument("--detect", action="store_true", help="Enable product detection / run on existing reels")
    parser.add_argument("--no-detect", action="store_true", help="Disable product detection during download")
    parser.add_argument("--search", action="store_true", help="Search Amazon for detected products")
    parser.add_argument("--no-search", action="store_true", help="Skip Amazon product search")
    parser.add_argument("--output", "-o", default="videos", help="Output folder (default: videos)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # If no CLI args provided, fall back to interactive mode
    if not args.username and not args.detect and not args.search:
        username = input("Enter Instagram username to scrape: ").strip()
        if not username:
            logger.error("Username cannot be empty.")
            sys.exit(1)

        max_reels_input = input("Max reels to fetch (leave blank for all): ").strip()
        max_reels = int(max_reels_input) if max_reels_input else None

        transcribe_input = input("Enable transcription? (y/n, default: y): ").strip().lower()
        transcribe = transcribe_input != "n"

        detect_input = input("Enable product detection? (y/n, default: n): ").strip().lower()
        detect = detect_input == "y"

        search = False
        if detect:
            search_input = input("Search Amazon for detected products? (y/n, default: n): ").strip().lower()
            search = search_input == "y"

        scrape_and_download_all_reels(
            username, max_reels=max_reels, transcribe=transcribe,
            detect=detect, search=search,
        )
    elif (args.detect or args.search) and not args.username:
        logger.error("--detect/--search requires --username (-u).")
        sys.exit(1)
    elif args.username:
        # Standalone modes: only flag + username, no scrape options
        has_scrape_opts = args.max_reels is not None or args.no_transcribe or args.no_detect or args.no_search

        if args.search and not args.detect and not has_scrape_opts:
            run_search_only(args.username, args.output)
        elif args.detect and not has_scrape_opts:
            run_detection_only(args.username, args.output)
        else:
            detect = not args.no_detect
            search = not args.no_search and detect
            if args.search:
                search = True
                detect = True
            scrape_and_download_all_reels(
                args.username,
                output_folder=args.output,
                max_reels=args.max_reels,
                transcribe=not args.no_transcribe,
                detect=detect,
                search=search,
            )
