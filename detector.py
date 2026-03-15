"""Product detection using Google Gemini Flash.

Sends the entire video to Gemini's multimodal API and asks it
to identify all products being promoted. Costs ~$0.002 per
30-second reel with Gemini 2.5 Flash.
"""

import json
import logging
import os
from typing import Optional

from pydantic import BaseModel, Field
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-2.5-flash"

PRODUCT_DETECTION_PROMPT = """\
You are analyzing a short Instagram Reel that promotes products available on Amazon.

Watch the entire video and identify ALL products shown or mentioned. Many reels showcase \
multiple products (e.g. "10 Amazon finds", "must-have products"). List every single one.

For each product, provide:
1. The product name (be specific — include brand if visible)
2. The brand name (if visible or mentioned)
3. The core product type in 2-4 words (e.g. "egg separator", "bottle opener", "insulated tumbler")
4. The product category
5. A short description of what the product does
6. Any specific claims made about the product
7. An Amazon search query: [product type] + [1-2 key FUNCTIONAL features].
   DO NOT include colors, patterns, decorative details, or brand names unless the brand IS the product.
   Keep it under 6 words. Examples:
   GOOD: "bread slicer adjustable thickness", "cup holder expander large bottles"
   BAD: "cute pink basketball-shaped ceramic egg separator for kitchen decor"
8. Your confidence that this product is being promoted (0.0 to 1.0)

If no clear product is being promoted, return an empty products list.
"""


class Product(BaseModel):
    """A single detected product."""
    product_name: str = Field(description="Name of the product being promoted")
    brand: Optional[str] = Field(default=None, description="Brand name if visible or mentioned")
    product_type: str = Field(description="Core product type in 2-4 words (e.g. 'egg separator', 'bottle opener')")
    category: str = Field(description="Product category (e.g. skincare, electronics)")
    description: str = Field(description="One-sentence description of the product")
    claims: list[str] = Field(default_factory=list, description="Specific claims made in the video")
    amazon_search_query: str = Field(description="Search query to find this product on Amazon")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score from 0.0 to 1.0")


class ProductDetection(BaseModel):
    """Schema for Gemini structured output — supports multiple products per reel."""
    products: list[Product] = Field(description="All products detected in the video")


MAX_INLINE_SIZE = 20 * 1024 * 1024  # 20 MB


def _create_client(api_key: str) -> genai.Client:
    """Create a Gemini API client."""
    return genai.Client(api_key=api_key)


def _read_video(video_path: str) -> bytes:
    """Read video file as bytes."""
    with open(video_path, "rb") as f:
        return f.read()


def detect_products(
    api_key: str,
    video_path: str,
    model: str = DEFAULT_MODEL,
    prompt: str = PRODUCT_DETECTION_PROMPT,
) -> dict:
    """Send a video to Gemini and identify all promoted products.

    Args:
        api_key: Google Gemini API key.
        video_path: Path to the video file (mp4).
        model: Gemini model ID to use.
        prompt: The analysis prompt.

    Returns:
        Parsed JSON dict with product detection results.

    Raises:
        FileNotFoundError: If video_path doesn't exist.
        ValueError: If response can't be parsed as JSON.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    file_size = os.path.getsize(video_path)
    client = _create_client(api_key)

    logger.info(f"Sending video to Gemini ({file_size / 1024 / 1024:.1f} MB): {video_path}")

    # Use inline_data for small files, Files API for larger ones
    if file_size <= MAX_INLINE_SIZE:
        video_bytes = _read_video(video_path)
        contents = types.Content(parts=[
            types.Part(inline_data=types.Blob(data=video_bytes, mime_type="video/mp4")),
            types.Part(text=prompt),
        ])
    else:
        logger.info("Video exceeds 20MB, uploading via Files API...")
        uploaded = client.files.upload(file=video_path)
        contents = [uploaded, prompt]

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=ProductDetection,
        ),
    )

    raw_text = response.text.strip()
    try:
        result = json.loads(raw_text)
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse Gemini response as JSON: {raw_text[:200]}")
        raise ValueError(f"Gemini returned invalid JSON: {raw_text[:200]}")

    products = result.get("products", [])
    logger.info(f"Detected {len(products)} product(s): {', '.join(p.get('product_name', '?') for p in products)}")
    return result


def is_detection_complete(reel_dir: str) -> bool:
    """Check if products.json already exists for this reel."""
    return os.path.exists(os.path.join(reel_dir, "products.json"))


def analyze_reel(reel_dir: str, api_key: str, model: str = DEFAULT_MODEL) -> dict | None:
    """Run Gemini product detection on a single reel.

    Args:
        reel_dir: Directory containing video.mp4.
        api_key: Gemini API key.
        model: Gemini model ID.

    Returns:
        Detection result dict, or None if skipped/failed.
    """
    video_path = os.path.join(reel_dir, "video.mp4")
    output_path = os.path.join(reel_dir, "products.json")

    if not os.path.exists(video_path):
        logger.warning(f"No video found at {video_path}, skipping.")
        return None

    if is_detection_complete(reel_dir):
        logger.info(f"Detection already complete for {reel_dir}, skipping.")
        return None

    try:
        result = detect_products(api_key, video_path, model=model)
    except Exception as e:
        logger.error(f"Detection failed for {reel_dir}: {e}")
        return None

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


def analyze_all_reels(
    username_dir: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
) -> None:
    """Batch-process all reels in a username directory with Gemini.

    Skips reels that already have products.json.

    Args:
        username_dir: Directory containing reel subdirectories.
        api_key: Gemini API key.
        model: Gemini model ID.
    """
    if not os.path.isdir(username_dir):
        logger.error(f"Directory not found: {username_dir}")
        return

    reel_dirs = sorted(
        entry.path
        for entry in os.scandir(username_dir)
        if entry.is_dir()
    )

    total = len(reel_dirs)
    skipped = 0
    analyzed = 0
    failed = 0

    for i, reel_dir in enumerate(reel_dirs, start=1):
        if is_detection_complete(reel_dir):
            skipped += 1
            continue

        logger.info(f"[{i}/{total}] Analyzing reel...")
        result = analyze_reel(reel_dir, api_key, model=model)
        if result is not None:
            analyzed += 1
        else:
            failed += 1

    logger.info(
        f"Detection complete: {analyzed} analyzed, {skipped} skipped, "
        f"{failed} failed, {total} total"
    )
