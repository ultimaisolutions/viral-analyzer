import yt_dlp
import time
import random
import os
import json
import cv2
import pytesseract
from playwright.sync_api import sync_playwright

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def download_reel(url, filename, output_folder="videos"):
    
    video_folder = os.path.join(output_folder, filename.replace('.mp4',''))

    os.makedirs(video_folder, exist_ok=True)
    ydl_opts = {
        'outtmpl': os.path.join(video_folder, filename),
        'format': 'best',
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        
        info = ydl.extract_info(url, download=True)

        metadata = {
            'url': url,
            'views': info.get('view_count'),
            'likes': info.get('like_count'),
            'comments': info.get('comment_count'),
            'caption': info.get('title'),
            'uploader': info.get('uploader'),
            'duration': info.get('duration'),
            'thumbnail': info.get('thumbnail'),
            'tags': info.get('tags'),
            'id': info.get('id'),
            'filename': filename
        }

        with open(os.path.join(video_folder, 'metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)
        return metadata


def get_all_reel_links(username):
    """
    Use Playwright to scrape all reel links from a creator's Instagram page.
    """
    reel_links = set()  # Use set to avoid duplicates

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        page = browser.new_page()

        # Go to the reels tab
        page.goto(f"https://www.instagram.com/{username}/reels/")
        page.wait_for_timeout(3000)

        # Optional: Login prompt
        input("If login is required, log in now. Press Enter when ready...")

        previous_count = 0
        scroll_attempts = 0
        max_attempts = 10  # Stop after 10 scrolls with no new content

        while scroll_attempts < max_attempts:
            # Extract all reel links using CSS selector
            links = page.query_selector_all('a[href*="/reel/"]')

            for link in links:
                href = link.get_attribute('href')
                if href:
                    # Build full URL
                    full_url = f"https://www.instagram.com{href}" if href.startswith('/') else href
                    reel_links.add(full_url)

            print(f"Found {len(reel_links)} reels so far...")

            # Check if we found new reels
            if len(reel_links) == previous_count:
                scroll_attempts += 1
            else:
                scroll_attempts = 0  # Reset counter if we found new reels
                previous_count = len(reel_links)

            # Scroll down
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(2000)  # Wait for new content to load
            
            #screenshot_num=+1
            #page.screenshot(path=f'/screenshots/{screenshot_num}')

            time.sleep(random.uniform(1,4))
        
        browser.close()

    return list(reel_links)


def scrape_and_download_all_reels(username, output_folder="videos"):
    """
    Scrape all reel links from a creator and download them.
    """
    print(f"Scraping reels from @{username}...")
    reel_links = get_all_reel_links(username)
    print(f"Found {len(reel_links)} reels total. Starting download...")

    for i, link in enumerate(reel_links, start=1):
        try:
            download_reel(link, f'{i}.mp4', output_folder)
            print(f"Downloaded {i}/{len(reel_links)}")
        except Exception as e:
            print(f"X Failed {i}/{len(reel_links)}: {e}")
        time.sleep(random.uniform(2, 7))

    print("Done!")


# === RUN ===
if __name__ == "__main__":
    username = input("Enter Instagram username to scrape: ")
    scrape_and_download_all_reels(username, output_folder=f"videos/{username}")





"""
import instaloader
import os
import time
import random

def download_all_reels(target_username, your_username="ultimaisolutions", output_folder="videos"):
    
    #Download reels from any public Instagram account.

    #Args:
    #    target_username: The account you want to download reels FROM
    #    your_username: YOUR account (used for authentication only)
    #    output_folder: Where to save the videos
    
    os.makedirs(output_folder, exist_ok=True)

    L = instaloader.Instaloader(
        dirname_pattern=output_folder,
        filename_pattern="{shortcode}",
        download_video_thumbnails=False,
        download_geotags=False,
        download_comments=False,
        save_metadata=False,
        post_metadata_txt_pattern=""
    )

    # Try to load existing session first (using YOUR account)
    try:
        L.load_session_from_file(your_username)
        print(f"Loaded existing session for {your_username}")
    except FileNotFoundError:
        # No session file, need to login with 2FA
        print("No session found, logging in...")
        try:
            L.login(your_username, os.environ.get("INSTA_PASSWORD", ""))
        except instaloader.TwoFactorAuthRequiredException:
            # Handle 2FA
            two_factor_code = input("Enter 2FA code: ")
            L.two_factor_login(two_factor_code)

        # Save session for next time
        L.save_session_to_file()
        print("Session saved!")

    # Now fetch the TARGET account's content
    print(f"Fetching reels from: {target_username}")
    profile = instaloader.Profile.from_username(L.context, target_username)

    for post in profile.get_posts():
        if post.is_video:
            print(f"Downloading: {post.shortcode}")
            L.download_post(post, target=output_folder)

# Examples:
# Download your own reels:
# download_all_reels("ultimaisolutions")

# Download from another creator:
# download_all_reels("some_other_creator")

# Download to a specific folder:
# download_all_reels("some_creator", output_folder="videos/some_creator")

download_all_reels("ultimaisolutions")
"""