"""Amazon product search using Gemini Google Search grounding.

Takes detected products from products.json and searches Amazon for
real listings using Gemini's built-in Google Search tool. Reuses
the existing GEMINI_API_KEY. Cost: ~$0.035/query after 1,500 free/day.
"""

import json
import logging
import os
import re
from datetime import datetime, timezone

from pydantic import BaseModel, Field
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-2.5-flash"

ASIN_PATTERN = re.compile(r'/(?:dp|gp/product|product)/([A-Z0-9]{10})')


def _extract_grounding_urls(response) -> list[dict]:
    """Extract URLs from Gemini grounding metadata.

    Returns list of {"title": ..., "uri": ...} dicts.
    """
    try:
        chunks = response.candidates[0].grounding_metadata.grounding_chunks
        return [
            {"title": getattr(c.web, "title", ""), "uri": c.web.uri}
            for c in (chunks or [])
            if hasattr(c, "web") and hasattr(c.web, "uri")
        ]
    except (IndexError, AttributeError):
        return []


def _extract_asin(url: str) -> str | None:
    """Extract ASIN from an Amazon URL (/dp/X, /gp/product/X, /product/X)."""
    match = ASIN_PATTERN.search(url)
    return match.group(1) if match else None


def _create_client(api_key: str) -> genai.Client:
    """Create a Gemini API client."""
    return genai.Client(api_key=api_key)

AMAZON_SEARCH_PROMPT = """\
You are an Amazon product research assistant. For each product listed below, \
search Amazon to find the best matching product listing.

Products to search for:
{products}

For each product, find:
1. The exact Amazon product page URL (must be a real amazon.com URL)
2. The ASIN (Amazon Standard Identification Number — the 10-character alphanumeric ID)
3. The current price as displayed on Amazon
4. The star rating (0.0 to 5.0)
5. The approximate number of reviews
6. Whether you are confident this is the correct match for the product

If you cannot find a product on Amazon, still include it in the results with \
is_match set to false and null values for URL, ASIN, price, rating, and review_count.

Return results in the same order as the input products.
"""

AMAZON_RETRY_PROMPT = """\
You are an Amazon product research assistant. The following products were NOT found \
in a previous search. Try broader, simplified queries.

Products to search for:
{products}

For each product, find a FUNCTIONALLY IDENTICAL product on Amazon. \
The exact brand, color, or style does not matter — find any product with the same \
core functionality.

For each product, find:
1. The exact Amazon product page URL (must be a real amazon.com URL)
2. The ASIN (Amazon Standard Identification Number — the 10-character alphanumeric ID)
3. The current price as displayed on Amazon
4. The star rating (0.0 to 5.0)
5. The approximate number of reviews
6. Whether you are confident this is the correct match for the product

If you cannot find a product on Amazon, still include it in the results with \
is_match set to false and null values for URL, ASIN, price, rating, and review_count.

Return results in the same order as the input products.
"""

PARSE_RESULTS_PROMPT = """\
Parse the following Amazon product search results into structured JSON.

Search results:
{search_results}

Amazon URLs found in search:
{amazon_urls}

For each product, match it to the most relevant Amazon URL above.
Extract the ASIN from the URL (10-character code after /dp/).

Return a JSON object matching this exact schema:
{{
  "results": [
    {{
      "product_name": "string",
      "amazon_url": "string or null (use a real amazon.com URL from the list above)",
      "asin": "string or null (10-character ASIN from the URL)",
      "price": "string or null",
      "rating": number or null,
      "review_count": number or null,
      "is_match": boolean
    }}
  ],
  "search_timestamp": "string (ISO 8601)"
}}
"""


class AmazonProduct(BaseModel):
    """A single Amazon product search result."""
    product_name: str = Field(description="Name of the product searched for")
    amazon_url: str | None = Field(default=None, description="Full Amazon product URL")
    asin: str | None = Field(default=None, description="Amazon Standard Identification Number")
    price: str | None = Field(default=None, description="Current price as displayed (e.g. '$24.99')")
    rating: float | None = Field(default=None, ge=0.0, le=5.0, description="Star rating (0.0-5.0)")
    review_count: int | None = Field(default=None, description="Number of reviews")
    is_match: bool = Field(description="Whether this is a confident match for the detected product")


class AmazonSearchResults(BaseModel):
    """All Amazon search results for products in a reel."""
    results: list[AmazonProduct] = Field(description="Amazon search results for each product")
    search_timestamp: str = Field(description="ISO timestamp of when search was performed")


def _post_process_results(results: list[dict]) -> list[dict]:
    """Normalize URLs and fill ASINs for a list of result dicts."""
    for r in results:
        url = r.get("amazon_url")
        if url and "vertexaisearch" in url:
            r["amazon_url"] = None
            url = None
        if url:
            asin = _extract_asin(url)
            if asin:
                r["asin"] = r.get("asin") or asin
                r["amazon_url"] = f"https://www.amazon.com/dp/{asin}"
    return results


def _retry_failed_products(
    client: genai.Client,
    failed_products: list[dict],
    model: str = DEFAULT_MODEL,
) -> list[dict]:
    """Retry Amazon search for products that failed the initial search.

    Uses product_type (falling back to product_name) as a simplified query.

    Args:
        client: Gemini API client.
        failed_products: Product dicts from products.json that failed initial search.
        model: Gemini model ID.

    Returns:
        List of result dicts (same length as failed_products).
    """
    search_tool = types.Tool(google_search=types.GoogleSearch())

    # Build simplified queries from product_type or product_name
    retry_queries = [
        p.get("product_type", p.get("product_name", "unknown"))
        for p in failed_products
    ]

    prompt = AMAZON_RETRY_PROMPT.format(products=json.dumps(retry_queries, indent=2))

    logger.info(f"Retrying Amazon search for {len(retry_queries)} failed product(s)...")

    # Step 1: Search with grounding
    search_response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[search_tool],
            temperature=0.1,
        ),
    )

    grounding_urls = _extract_grounding_urls(search_response)
    amazon_urls = [u for u in grounding_urls if "amazon.com" in u.get("uri", "")]
    search_text = (search_response.text or "").strip()

    logger.info(
        f"Retry grounding returned {len(search_text)} chars, "
        f"{len(amazon_urls)} Amazon URL(s)"
    )

    # Early return if no data at all
    if not search_text and not amazon_urls:
        logger.warning("Retry search returned no text and no Amazon URLs")
        return [
            {
                "product_name": q,
                "amazon_url": None,
                "asin": None,
                "price": None,
                "rating": None,
                "review_count": None,
                "is_match": False,
            }
            for q in retry_queries
        ]

    # Step 2: Parse into structured JSON
    parse_prompt = PARSE_RESULTS_PROMPT.format(
        search_results=search_text or "(no text returned — use URLs below)",
        amazon_urls=json.dumps(amazon_urls, indent=2),
    )
    parse_response = client.models.generate_content(
        model=model,
        contents=parse_prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=AmazonSearchResults,
        ),
    )

    raw_text = parse_response.text.strip()
    try:
        result = json.loads(raw_text)
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse retry response as JSON: {raw_text[:200]}")
        return [
            {
                "product_name": q,
                "amazon_url": None,
                "asin": None,
                "price": None,
                "rating": None,
                "review_count": None,
                "is_match": False,
            }
            for q in retry_queries
        ]

    retry_results = _post_process_results(result.get("results", []))

    # Pad/truncate to match input length
    while len(retry_results) < len(failed_products):
        retry_results.append({
            "product_name": retry_queries[len(retry_results)],
            "amazon_url": None,
            "asin": None,
            "price": None,
            "rating": None,
            "review_count": None,
            "is_match": False,
        })

    return retry_results[:len(failed_products)]


def search_amazon_products(
    api_key: str,
    products: list[dict],
    model: str = DEFAULT_MODEL,
) -> dict:
    """Search Amazon for detected products using Gemini + Google Search grounding.

    Args:
        api_key: Gemini API key (same one used for detection).
        products: List of product dicts from products.json.
        model: Gemini model ID to use.

    Returns:
        Dict matching AmazonSearchResults schema.

    Raises:
        ValueError: If response can't be parsed as JSON.
    """
    if not products:
        return {
            "results": [],
            "search_timestamp": datetime.now(timezone.utc).isoformat(),
        }

    client = _create_client(api_key)
    search_tool = types.Tool(google_search=types.GoogleSearch())

    product_queries = [
        p.get("amazon_search_query", p.get("product_name", "unknown"))
        for p in products
    ]
    prompt = AMAZON_SEARCH_PROMPT.format(products=json.dumps(product_queries, indent=2))

    logger.info(f"Searching Amazon for {len(product_queries)} product(s) via Gemini Google Search...")

    # Step 1: Search with Google Search grounding (no structured output — API doesn't support both)
    search_response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[search_tool],
            temperature=0.1,
        ),
    )

    # Extract grounding URLs (available even when text is None)
    grounding_urls = _extract_grounding_urls(search_response)
    amazon_urls = [u for u in grounding_urls if "amazon.com" in u.get("uri", "")]

    # Get text if available, fall back to empty string
    search_text = (search_response.text or "").strip()
    logger.info(
        f"Google Search grounding returned {len(search_text)} chars, "
        f"{len(amazon_urls)} Amazon URL(s)"
    )

    # Early return if no data at all
    if not search_text and not amazon_urls:
        logger.warning("Google Search returned no text and no Amazon URLs")
        return {
            "results": [
                {
                    "product_name": q,
                    "amazon_url": None,
                    "asin": None,
                    "price": None,
                    "rating": None,
                    "review_count": None,
                    "is_match": False,
                }
                for q in product_queries
            ],
            "search_timestamp": datetime.now(timezone.utc).isoformat(),
        }

    # Step 2: Parse search results into structured JSON
    parse_prompt = PARSE_RESULTS_PROMPT.format(
        search_results=search_text or "(no text returned — use URLs below)",
        amazon_urls=json.dumps(amazon_urls, indent=2),
    )
    parse_response = client.models.generate_content(
        model=model,
        contents=parse_prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=AmazonSearchResults,
        ),
    )

    raw_text = parse_response.text.strip()
    try:
        result = json.loads(raw_text)
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse Gemini response as JSON: {raw_text[:200]}")
        raise ValueError(f"Gemini returned invalid JSON: {raw_text[:200]}")

    # Post-process: normalize URLs and fill ASINs
    _post_process_results(result.get("results", []))

    results = result.get("results", [])
    found = sum(1 for r in results if r.get("is_match"))
    logger.info(f"Amazon search complete: {found}/{len(results)} products matched")

    # Retry failed products with simplified queries (max 1 retry)
    failed_indices = [
        i for i, r in enumerate(results)
        if not r.get("is_match") and r.get("amazon_url") is None
    ]

    if failed_indices:
        failed_products = [products[i] for i in failed_indices]
        logger.info(f"Retrying {len(failed_products)} failed product(s) with simplified queries...")
        retry_results = _retry_failed_products(client, failed_products, model)
        for idx, retry_result in zip(failed_indices, retry_results):
            if retry_result.get("is_match"):
                results[idx] = retry_result

        found_after_retry = sum(1 for r in results if r.get("is_match"))
        logger.info(f"After retry: {found_after_retry}/{len(results)} products matched")

    result["search_timestamp"] = datetime.now(timezone.utc).isoformat()

    return result


def is_search_complete(reel_dir: str) -> bool:
    """Check if amazon_results.json already exists for this reel."""
    return os.path.exists(os.path.join(reel_dir, "amazon_results.json"))


def search_reel_products(
    reel_dir: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
) -> dict | None:
    """Search Amazon for products detected in a single reel.

    Args:
        reel_dir: Directory containing products.json.
        api_key: Gemini API key.
        model: Gemini model ID.

    Returns:
        Search result dict, or None if skipped/failed.
    """
    products_path = os.path.join(reel_dir, "products.json")
    output_path = os.path.join(reel_dir, "amazon_results.json")

    if not os.path.exists(products_path):
        logger.warning(f"No products.json found at {reel_dir}, skipping search.")
        return None

    if is_search_complete(reel_dir):
        logger.info(f"Amazon search already complete for {reel_dir}, skipping.")
        return None

    with open(products_path, "r", encoding="utf-8") as f:
        detection = json.load(f)

    products = detection.get("products", [])
    if not products:
        logger.info(f"No products detected in {reel_dir}, skipping search.")
        return None

    try:
        result = search_amazon_products(api_key, products, model=model)
    except (ValueError, OSError) as e:
        logger.error(f"Amazon search failed for {reel_dir}: {e}")
        return None

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


def search_all_reels(
    username_dir: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
) -> None:
    """Batch-search Amazon for all reels in a username directory.

    Skips reels that already have amazon_results.json or lack products.json.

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
    searched = 0
    failed = 0
    no_detection = 0

    for i, reel_dir in enumerate(reel_dirs, start=1):
        if is_search_complete(reel_dir):
            skipped += 1
            continue

        products_path = os.path.join(reel_dir, "products.json")
        if not os.path.exists(products_path):
            no_detection += 1
            continue

        logger.info(f"[{i}/{total}] Searching Amazon for reel products...")
        result = search_reel_products(reel_dir, api_key, model=model)
        if result is not None:
            searched += 1
        else:
            failed += 1

    if no_detection:
        logger.warning(
            f"{no_detection} reel(s) have no products.json — run --detect first to generate detection results"
        )

    logger.info(
        f"Amazon search complete: {searched} searched, {skipped} skipped, "
        f"{failed} failed, {total} total"
    )
