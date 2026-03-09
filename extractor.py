import os
import sys
import json
import time
import random
import logging

import requests
from dotenv import load_dotenv
from elevenlabs import ElevenLabs

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_config() -> dict:
    """Load and validate API keys from .env file."""
    load_dotenv()
    sc_key = os.getenv("SCRAPECREATORS_API_KEY", "").strip()
    el_key = os.getenv("ELEVENLABS_API_KEY", "").strip()

    if not sc_key:
        logger.error("SCRAPECREATORS_API_KEY is missing. Add it to your .env file.")
        sys.exit(1)
    if not el_key:
        logger.error("ELEVENLABS_API_KEY is missing. Add it to your .env file.")
        sys.exit(1)

    return {"sc_key": sc_key, "el_key": el_key}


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


def process_reel(metadata: dict, output_folder: str, el_key: str) -> None:
    """Download a single reel, transcribe it, and save metadata + transcript."""
    code = metadata["code"]
    if not code:
        logger.warning("Reel has no code, skipping.")
        return

    reel_dir = os.path.join(output_folder, code)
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

    if not os.path.exists(transcript_path):
        transcript = transcribe_video(el_key, video_path)
        with open(transcript_path, "w", encoding="utf-8") as f:
            f.write(transcript)
    else:
        logger.info(f"Transcript already exists for {code}, skipping.")

    saved_metadata = {k: v for k, v in metadata.items() if k != "video_url"}
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(saved_metadata, f, indent=2, ensure_ascii=False)


def scrape_and_download_all_reels(username: str, output_folder: str = "videos", max_reels: int | None = None) -> None:
    """Main orchestrator: fetch all reels, download, transcribe, save."""
    config = load_config()
    sc_key = config["sc_key"]
    el_key = config["el_key"]

    user_folder = os.path.join(output_folder, username)
    os.makedirs(user_folder, exist_ok=True)

    logger.info(f"Fetching reels for @{username}..." + (f" (limit: {max_reels})" if max_reels else ""))
    items = fetch_all_reels(sc_key, username, max_reels)
    logger.info(f"Found {len(items)} reels total.")

    for i, item in enumerate(items, start=1):
        metadata = extract_reel_metadata(item)
        logger.info(f"Processing reel {i}/{len(items)}: {metadata['code']}")
        process_reel(metadata, user_folder, el_key)
        time.sleep(random.uniform(1, 3))

    logger.info("Done!")


if __name__ == "__main__":
    username = input("Enter Instagram username to scrape: ").strip()
    if not username:
        logger.error("Username cannot be empty.")
        sys.exit(1)

    max_reels_input = input("Max reels to fetch (leave blank for all): ").strip()
    max_reels = int(max_reels_input) if max_reels_input else None

    scrape_and_download_all_reels(username, max_reels=max_reels)
