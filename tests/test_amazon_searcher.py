"""Tests for the Amazon product search pipeline."""

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from amazon_searcher import (
    AmazonProduct,
    AmazonSearchResults,
    search_amazon_products,
    search_reel_products,
    search_all_reels,
    is_search_complete,
    _extract_asin,
    _extract_grounding_urls,
    _retry_failed_products,
    _post_process_results,
)


@pytest.fixture
def sample_amazon_result():
    return {
        "results": [
            {
                "product_name": "CeraVe Moisturizing Cream",
                "amazon_url": "https://www.amazon.com/dp/B00TTD9BRC",
                "asin": "B00TTD9BRC",
                "price": "$16.08",
                "rating": 4.7,
                "review_count": 142000,
                "is_match": True,
            }
        ],
        "search_timestamp": "2026-03-10T12:00:00+00:00",
    }


@pytest.fixture
def sample_products():
    return [
        {
            "product_name": "CeraVe Moisturizing Cream",
            "brand": "CeraVe",
            "product_type": "moisturizing cream",
            "category": "skincare",
            "description": "A daily moisturizing cream",
            "claims": [],
            "amazon_search_query": "CeraVe Moisturizing Cream",
            "confidence": 0.95,
        }
    ]


@pytest.fixture
def multi_amazon_result():
    return {
        "results": [
            {
                "product_name": "CeraVe Moisturizing Cream",
                "amazon_url": "https://www.amazon.com/dp/B00TTD9BRC",
                "asin": "B00TTD9BRC",
                "price": "$16.08",
                "rating": 4.7,
                "review_count": 142000,
                "is_match": True,
            },
            {
                "product_name": "Stanley Quencher Tumbler",
                "amazon_url": "https://www.amazon.com/dp/B0CX4YHP7W",
                "asin": "B0CX4YHP7W",
                "price": "$35.00",
                "rating": 4.6,
                "review_count": 55000,
                "is_match": True,
            },
        ],
        "search_timestamp": "2026-03-10T12:00:00+00:00",
    }


@pytest.fixture
def reel_dir_with_products(tmp_path, sample_products):
    """Create a reel directory with products.json."""
    reel = tmp_path / "test_reel"
    reel.mkdir()
    (reel / "video.mp4").write_bytes(b"\x00" * 100)
    with open(reel / "products.json", "w") as f:
        json.dump({"products": sample_products}, f)
    return str(reel)


@pytest.fixture
def username_dir(tmp_path, sample_products):
    """Create a username directory with multiple reel subdirectories."""
    user = tmp_path / "test_user"
    user.mkdir()
    for code in ["reel_a", "reel_b", "reel_c"]:
        reel = user / code
        reel.mkdir()
        (reel / "video.mp4").write_bytes(b"\x00" * 100)
        with open(reel / "products.json", "w") as f:
            json.dump({"products": sample_products}, f)
    return str(user)


def _make_grounding_chunk(title, uri):
    """Create a mock grounding chunk with web.title and web.uri."""
    chunk = MagicMock()
    chunk.web.title = title
    chunk.web.uri = uri
    return chunk


def _mock_search_response(text="Found: CeraVe Moisturizing Cream on Amazon at $16.08", amazon_urls=None):
    """Create a mock search response with optional grounding metadata."""
    response = MagicMock()
    response.text = text

    if amazon_urls is not None:
        chunks = [_make_grounding_chunk(t, u) for t, u in amazon_urls]
        response.candidates = [MagicMock()]
        response.candidates[0].grounding_metadata.grounding_chunks = chunks
    else:
        # Default: no grounding metadata
        response.candidates = [MagicMock()]
        response.candidates[0].grounding_metadata.grounding_chunks = []

    return response


def _mock_two_step_client(sample_result_dict, search_text=None, amazon_urls=None):
    """Create a mock client that handles the two-step search+parse flow.

    Step 1 (search with grounding) returns plain text + grounding metadata.
    Step 2 (parse into JSON) returns the structured result.
    """
    search_response = _mock_search_response(
        text=search_text if search_text is not None else "Found: CeraVe Moisturizing Cream on Amazon at $16.08",
        amazon_urls=amazon_urls,
    )

    parse_response = MagicMock()
    parse_response.text = json.dumps(sample_result_dict)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [search_response, parse_response]
    return mock_client


class TestSearchAmazonProducts:
    def test_searches_single_product(self, sample_products, sample_amazon_result):
        mock_client = _mock_two_step_client(sample_amazon_result)

        with patch("amazon_searcher._create_client", return_value=mock_client):
            result = search_amazon_products("fake_key", sample_products)

        assert len(result["results"]) == 1
        assert result["results"][0]["amazon_url"] == "https://www.amazon.com/dp/B00TTD9BRC"
        assert result["results"][0]["asin"] == "B00TTD9BRC"
        assert result["results"][0]["is_match"] is True

    def test_searches_multiple_products(self, multi_amazon_result):
        products = [
            {"product_name": "CeraVe Moisturizing Cream", "amazon_search_query": "CeraVe Moisturizing Cream"},
            {"product_name": "Stanley Quencher Tumbler", "amazon_search_query": "Stanley Quencher 40oz"},
        ]

        mock_client = _mock_two_step_client(multi_amazon_result)

        with patch("amazon_searcher._create_client", return_value=mock_client):
            result = search_amazon_products("fake_key", products)

        assert len(result["results"]) == 2

    def test_handles_no_products(self):
        result = search_amazon_products("fake_key", [])
        assert result["results"] == []
        assert "search_timestamp" in result

    def test_handles_product_not_found(self):
        not_found_result = {
            "results": [
                {
                    "product_name": "Obscure Product XYZ",
                    "amazon_url": None,
                    "asin": None,
                    "price": None,
                    "rating": None,
                    "review_count": None,
                    "is_match": False,
                }
            ],
            "search_timestamp": "2026-03-10T12:00:00+00:00",
        }

        # Need 4 responses: initial search + parse + retry search + retry parse
        retry_result = {
            "results": [
                {
                    "product_name": "Obscure Product XYZ",
                    "amazon_url": None,
                    "asin": None,
                    "price": None,
                    "rating": None,
                    "review_count": None,
                    "is_match": False,
                }
            ],
            "search_timestamp": "2026-03-10T12:01:00+00:00",
        }

        search_resp1 = _mock_search_response(text="Nothing found")
        parse_resp1 = MagicMock()
        parse_resp1.text = json.dumps(not_found_result)
        retry_search = _mock_search_response(text="Still nothing")
        retry_parse = MagicMock()
        retry_parse.text = json.dumps(retry_result)

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            search_resp1, parse_resp1, retry_search, retry_parse,
        ]

        with patch("amazon_searcher._create_client", return_value=mock_client):
            result = search_amazon_products("fake_key", [{"product_name": "Obscure Product XYZ"}])

        assert result["results"][0]["is_match"] is False
        assert result["results"][0]["amazon_url"] is None
        assert result["results"][0]["asin"] is None

    def test_raises_on_invalid_json(self):
        search_response = _mock_search_response(text="Some search results text")

        parse_response = MagicMock()
        parse_response.text = "not valid json at all"

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [search_response, parse_response]

        with patch("amazon_searcher._create_client", return_value=mock_client):
            with pytest.raises(ValueError, match="invalid JSON"):
                search_amazon_products("fake_key", [{"product_name": "Test"}])

    def test_handles_api_failure(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = Exception("API error")

        with patch("amazon_searcher._create_client", return_value=mock_client):
            with pytest.raises(Exception, match="API error"):
                search_amazon_products("fake_key", [{"product_name": "Test"}])

    def test_uses_google_search_tool_in_first_call(self, sample_products, sample_amazon_result):
        mock_client = _mock_two_step_client(sample_amazon_result)

        with patch("amazon_searcher._create_client", return_value=mock_client):
            search_amazon_products("fake_key", sample_products)

        # First call should use google_search tool
        first_call = mock_client.models.generate_content.call_args_list[0]
        config = first_call.kwargs["config"]
        assert config.tools is not None
        assert len(config.tools) == 1

        # Second call should use structured JSON output (no tools)
        second_call = mock_client.models.generate_content.call_args_list[1]
        config2 = second_call.kwargs["config"]
        assert config2.response_mime_type == "application/json"

    def test_uses_amazon_search_query_field(self, sample_amazon_result):
        products = [{"product_name": "Some Cream", "amazon_search_query": "CeraVe Moisturizing Cream 16oz"}]

        mock_client = _mock_two_step_client(sample_amazon_result)

        with patch("amazon_searcher._create_client", return_value=mock_client):
            search_amazon_products("fake_key", products)

        # First call (search) should contain the amazon_search_query
        first_call = mock_client.models.generate_content.call_args_list[0]
        prompt = first_call.kwargs["contents"]
        assert "CeraVe Moisturizing Cream 16oz" in prompt

    def test_makes_two_api_calls(self, sample_products, sample_amazon_result):
        mock_client = _mock_two_step_client(sample_amazon_result)

        with patch("amazon_searcher._create_client", return_value=mock_client):
            search_amazon_products("fake_key", sample_products)

        assert mock_client.models.generate_content.call_count == 2


class TestSearchReelProducts:
    def test_skips_when_no_products_json(self, tmp_path):
        reel = tmp_path / "empty_reel"
        reel.mkdir()
        result = search_reel_products(str(reel), "fake_key")
        assert result is None

    def test_skips_when_already_searched(self, reel_dir_with_products, sample_amazon_result):
        output = os.path.join(reel_dir_with_products, "amazon_results.json")
        with open(output, "w") as f:
            json.dump(sample_amazon_result, f)

        result = search_reel_products(reel_dir_with_products, "fake_key")
        assert result is None

    def test_saves_results(self, reel_dir_with_products, sample_amazon_result):
        mock_client = _mock_two_step_client(sample_amazon_result)

        with patch("amazon_searcher._create_client", return_value=mock_client):
            result = search_reel_products(reel_dir_with_products, "fake_key")

        assert result is not None
        assert len(result["results"]) == 1

        output_path = os.path.join(reel_dir_with_products, "amazon_results.json")
        assert os.path.exists(output_path)
        with open(output_path) as f:
            saved = json.load(f)
        assert saved["results"][0]["asin"] == "B00TTD9BRC"

    def test_returns_none_on_failure(self, reel_dir_with_products):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = ValueError("API error")

        with patch("amazon_searcher._create_client", return_value=mock_client):
            result = search_reel_products(reel_dir_with_products, "fake_key")

        assert result is None
        assert not os.path.exists(os.path.join(reel_dir_with_products, "amazon_results.json"))

    def test_skips_empty_products_list(self, tmp_path):
        reel = tmp_path / "no_products"
        reel.mkdir()
        with open(reel / "products.json", "w") as f:
            json.dump({"products": []}, f)

        result = search_reel_products(str(reel), "fake_key")
        assert result is None


class TestSearchAllReels:
    def test_processes_all_reels(self, username_dir, sample_amazon_result):
        # 3 reels × 2 calls each = 6 responses needed
        search_resp = _mock_search_response(text="Found products on Amazon")
        parse_resp = MagicMock()
        parse_resp.text = json.dumps(sample_amazon_result)

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            search_resp, parse_resp,
            search_resp, parse_resp,
            search_resp, parse_resp,
        ]

        with patch("amazon_searcher._create_client", return_value=mock_client):
            search_all_reels(username_dir, "fake_key")

        for code in ["reel_a", "reel_b", "reel_c"]:
            output = os.path.join(username_dir, code, "amazon_results.json")
            assert os.path.exists(output)

    def test_skips_already_searched(self, username_dir, sample_amazon_result):
        with open(os.path.join(username_dir, "reel_a", "amazon_results.json"), "w") as f:
            json.dump(sample_amazon_result, f)

        # 2 remaining reels × 2 calls each = 4 responses
        search_resp = _mock_search_response(text="Found products on Amazon")
        parse_resp = MagicMock()
        parse_resp.text = json.dumps(sample_amazon_result)

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            search_resp, parse_resp,
            search_resp, parse_resp,
        ]

        with patch("amazon_searcher._create_client", return_value=mock_client):
            search_all_reels(username_dir, "fake_key")

        # 2 reels × 2 calls = 4
        assert mock_client.models.generate_content.call_count == 4

    def test_handles_nonexistent_dir(self):
        search_all_reels("/nonexistent/dir", "fake_key")


class TestIsSearchComplete:
    def test_false_when_no_amazon_results(self, tmp_path):
        assert not is_search_complete(str(tmp_path))

    def test_true_when_amazon_results_exists(self, tmp_path):
        with open(tmp_path / "amazon_results.json", "w") as f:
            json.dump({}, f)
        assert is_search_complete(str(tmp_path))


class TestSchemas:
    def test_amazon_product_validates(self):
        product = AmazonProduct(
            product_name="CeraVe Moisturizing Cream",
            amazon_url="https://www.amazon.com/dp/B00TTD9BRC",
            asin="B00TTD9BRC",
            price="$16.08",
            rating=4.7,
            review_count=142000,
            is_match=True,
        )
        assert product.product_name == "CeraVe Moisturizing Cream"
        assert product.asin == "B00TTD9BRC"

    def test_optional_fields_nullable(self):
        product = AmazonProduct(
            product_name="Unknown Product",
            amazon_url=None,
            asin=None,
            price=None,
            rating=None,
            review_count=None,
            is_match=False,
        )
        assert product.amazon_url is None
        assert product.asin is None
        assert product.price is None
        assert product.rating is None
        assert product.review_count is None

    def test_rating_bounds(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            AmazonProduct(
                product_name="Test",
                is_match=True,
                rating=5.5,
            )

    def test_amazon_search_results_validates(self):
        results = AmazonSearchResults(
            results=[
                AmazonProduct(product_name="A", is_match=True),
                AmazonProduct(product_name="B", is_match=False),
            ],
            search_timestamp="2026-03-10T12:00:00+00:00",
        )
        assert len(results.results) == 2

    def test_empty_results_valid(self):
        results = AmazonSearchResults(
            results=[],
            search_timestamp="2026-03-10T12:00:00+00:00",
        )
        assert results.results == []


class TestExtractAsin:
    def test_extract_asin_from_dp_url(self):
        assert _extract_asin("https://www.amazon.com/dp/B00TTD9BRC") == "B00TTD9BRC"

    def test_extract_asin_from_dp_url_with_path(self):
        url = "https://www.amazon.com/CeraVe-Moisturizing-Cream/dp/B00TTD9BRC/ref=sr_1_1"
        assert _extract_asin(url) == "B00TTD9BRC"

    def test_extract_asin_from_gp_url(self):
        assert _extract_asin("https://www.amazon.com/gp/product/B00TTD9BRC") == "B00TTD9BRC"

    def test_extract_asin_returns_none_for_non_amazon(self):
        assert _extract_asin("https://www.google.com/search?q=test") is None

    def test_extract_asin_returns_none_for_no_asin(self):
        assert _extract_asin("https://www.amazon.com/s?k=cream") is None


class TestExtractGroundingUrls:
    def test_extracts_urls_from_chunks(self):
        response = _mock_search_response(
            amazon_urls=[
                ("CeraVe Cream", "https://www.amazon.com/dp/B00TTD9BRC"),
                ("Stanley Tumbler", "https://www.amazon.com/dp/B0CX4YHP7W"),
            ]
        )
        urls = _extract_grounding_urls(response)
        assert len(urls) == 2
        assert urls[0]["uri"] == "https://www.amazon.com/dp/B00TTD9BRC"
        assert urls[1]["title"] == "Stanley Tumbler"

    def test_returns_empty_for_no_metadata(self):
        response = MagicMock()
        response.candidates = [MagicMock()]
        response.candidates[0].grounding_metadata = None
        urls = _extract_grounding_urls(response)
        assert urls == []

    def test_returns_empty_for_no_candidates(self):
        response = MagicMock()
        response.candidates = []
        urls = _extract_grounding_urls(response)
        assert urls == []

    def test_returns_empty_for_none_chunks(self):
        response = MagicMock()
        response.candidates = [MagicMock()]
        response.candidates[0].grounding_metadata.grounding_chunks = None
        urls = _extract_grounding_urls(response)
        assert urls == []


class TestNoneTextHandling:
    def test_handles_none_text_with_grounding_urls(self, sample_amazon_result):
        """When .text is None but grounding URLs exist, should not crash and should use URLs."""
        mock_client = _mock_two_step_client(
            sample_amazon_result,
            search_text=None,
            amazon_urls=[("CeraVe", "https://www.amazon.com/dp/B00TTD9BRC")],
        )

        with patch("amazon_searcher._create_client", return_value=mock_client):
            result = search_amazon_products(
                "fake_key",
                [{"product_name": "CeraVe Cream", "amazon_search_query": "CeraVe Cream"}],
            )

        assert len(result["results"]) == 1
        # Should still make the parse call (2 total calls)
        assert mock_client.models.generate_content.call_count == 2

    def test_handles_none_text_no_grounding(self):
        """When both .text is None and no grounding URLs, should return fallback results."""
        search_response = MagicMock()
        search_response.text = None
        search_response.candidates = [MagicMock()]
        search_response.candidates[0].grounding_metadata.grounding_chunks = []

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [search_response]

        with patch("amazon_searcher._create_client", return_value=mock_client):
            result = search_amazon_products(
                "fake_key",
                [{"product_name": "Test Product", "amazon_search_query": "Test Product"}],
            )

        assert len(result["results"]) == 1
        assert result["results"][0]["is_match"] is False
        assert result["results"][0]["amazon_url"] is None
        assert result["results"][0]["product_name"] == "Test Product"
        # Should only make 1 call (no parse step needed)
        assert mock_client.models.generate_content.call_count == 1


class TestPostProcessing:
    def test_normalizes_amazon_urls(self, sample_amazon_result):
        """URLs with /dp/ASIN should be normalized to canonical form."""
        sample_amazon_result["results"][0]["amazon_url"] = \
            "https://www.amazon.com/CeraVe-Moisturizing-Cream/dp/B00TTD9BRC/ref=sr_1_1"

        mock_client = _mock_two_step_client(sample_amazon_result)

        with patch("amazon_searcher._create_client", return_value=mock_client):
            result = search_amazon_products(
                "fake_key",
                [{"product_name": "CeraVe", "amazon_search_query": "CeraVe"}],
            )

        assert result["results"][0]["amazon_url"] == "https://www.amazon.com/dp/B00TTD9BRC"
        assert result["results"][0]["asin"] == "B00TTD9BRC"

    def test_discards_vertexai_redirect_urls(self):
        """vertexaisearch.cloud.google.com URLs should be discarded."""
        redirect_result = {
            "results": [
                {
                    "product_name": "Test Product",
                    "amazon_url": "https://vertexaisearch.cloud.google.com/redirect?url=https://amazon.com/dp/B123",
                    "asin": None,
                    "price": "$10.00",
                    "rating": 4.0,
                    "review_count": 100,
                    "is_match": True,
                }
            ],
            "search_timestamp": "2026-03-10T12:00:00+00:00",
        }
        mock_client = _mock_two_step_client(redirect_result)

        with patch("amazon_searcher._create_client", return_value=mock_client):
            result = search_amazon_products(
                "fake_key",
                [{"product_name": "Test", "amazon_search_query": "Test"}],
            )

        assert result["results"][0]["amazon_url"] is None

    def test_fills_asin_from_url(self):
        """ASIN should be extracted from URL if not already set."""
        result_with_url_no_asin = {
            "results": [
                {
                    "product_name": "CeraVe",
                    "amazon_url": "https://www.amazon.com/dp/B00TTD9BRC",
                    "asin": None,
                    "price": "$16.08",
                    "rating": 4.7,
                    "review_count": 142000,
                    "is_match": True,
                }
            ],
            "search_timestamp": "2026-03-10T12:00:00+00:00",
        }
        mock_client = _mock_two_step_client(result_with_url_no_asin)

        with patch("amazon_searcher._create_client", return_value=mock_client):
            result = search_amazon_products(
                "fake_key",
                [{"product_name": "CeraVe", "amazon_search_query": "CeraVe"}],
            )

        assert result["results"][0]["asin"] == "B00TTD9BRC"

    def test_injects_urls_into_parse_prompt(self, sample_amazon_result):
        """Second Gemini call should contain extracted Amazon URLs in prompt."""
        mock_client = _mock_two_step_client(
            sample_amazon_result,
            amazon_urls=[("CeraVe", "https://www.amazon.com/dp/B00TTD9BRC")],
        )

        with patch("amazon_searcher._create_client", return_value=mock_client):
            search_amazon_products(
                "fake_key",
                [{"product_name": "CeraVe", "amazon_search_query": "CeraVe"}],
            )

        second_call = mock_client.models.generate_content.call_args_list[1]
        prompt = second_call.kwargs["contents"]
        assert "amazon.com/dp/B00TTD9BRC" in prompt


class TestRetryLogic:
    """Tests for the per-product retry mechanism."""

    def test_retries_failed_products(self):
        """Retry is triggered for products with is_match=False and no URL."""
        # Initial search: product A succeeds, product B fails
        initial_result = {
            "results": [
                {"product_name": "Product A", "amazon_url": "https://www.amazon.com/dp/B00AAAAAAA",
                 "asin": "B00AAAAAAA", "price": "$10", "rating": 4.5, "review_count": 100, "is_match": True},
                {"product_name": "Product B", "amazon_url": None,
                 "asin": None, "price": None, "rating": None, "review_count": None, "is_match": False},
            ],
            "search_timestamp": "2026-03-10T12:00:00+00:00",
        }
        # Retry: product B now succeeds
        retry_result = {
            "results": [
                {"product_name": "Product B", "amazon_url": "https://www.amazon.com/dp/B00BBBBBB",
                 "asin": "B00BBBBBB", "price": "$20", "rating": 4.0, "review_count": 50, "is_match": True},
            ],
            "search_timestamp": "2026-03-10T12:01:00+00:00",
        }

        products = [
            {"product_name": "Product A", "product_type": "widget", "amazon_search_query": "widget A"},
            {"product_name": "Product B", "product_type": "gadget", "amazon_search_query": "gadget B"},
        ]

        # Build mock: initial search (2 calls) + retry (2 calls)
        search_resp1 = _mock_search_response(text="Found Product A")
        parse_resp1 = MagicMock()
        parse_resp1.text = json.dumps(initial_result)
        retry_search_resp = _mock_search_response(text="Found Product B")
        retry_parse_resp = MagicMock()
        retry_parse_resp.text = json.dumps(retry_result)

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            search_resp1, parse_resp1, retry_search_resp, retry_parse_resp,
        ]

        with patch("amazon_searcher._create_client", return_value=mock_client):
            result = search_amazon_products("fake_key", products)

        # Both products should now be matched
        assert result["results"][0]["is_match"] is True
        assert result["results"][1]["is_match"] is True
        assert result["results"][1]["amazon_url"] == "https://www.amazon.com/dp/B00BBBBBB"
        # 4 total API calls: 2 initial + 2 retry
        assert mock_client.models.generate_content.call_count == 4

    def test_no_retry_when_all_succeed(self):
        """No retry when all products match on first attempt."""
        all_matched = {
            "results": [
                {"product_name": "Product A", "amazon_url": "https://www.amazon.com/dp/B00AAAAAAA",
                 "asin": "B00AAAAAAA", "price": "$10", "rating": 4.5, "review_count": 100, "is_match": True},
            ],
            "search_timestamp": "2026-03-10T12:00:00+00:00",
        }

        mock_client = _mock_two_step_client(all_matched)

        with patch("amazon_searcher._create_client", return_value=mock_client):
            result = search_amazon_products("fake_key", [
                {"product_name": "Product A", "amazon_search_query": "widget A"},
            ])

        assert result["results"][0]["is_match"] is True
        # Only 2 calls: search + parse, no retry
        assert mock_client.models.generate_content.call_count == 2

    def test_retry_uses_product_type(self):
        """Retry query uses product_type field, not amazon_search_query."""
        mock_client = MagicMock()

        retry_result = {
            "results": [
                {"product_name": "Egg Separator", "amazon_url": None,
                 "asin": None, "price": None, "rating": None, "review_count": None, "is_match": False},
            ],
            "search_timestamp": "2026-03-10T12:00:00+00:00",
        }

        search_resp = _mock_search_response(text="Found egg separator")
        parse_resp = MagicMock()
        parse_resp.text = json.dumps(retry_result)

        mock_client.models.generate_content.side_effect = [search_resp, parse_resp]

        failed_products = [
            {"product_name": "Basketball Egg Separator", "product_type": "egg separator",
             "amazon_search_query": "basketball egg separator kitchen"},
        ]

        _retry_failed_products(mock_client, failed_products)

        # First call (search) should contain "egg separator" (product_type), not the full search query
        first_call = mock_client.models.generate_content.call_args_list[0]
        prompt = first_call.kwargs["contents"]
        assert "egg separator" in prompt
        assert "basketball" not in prompt

    def test_retry_falls_back_to_product_name(self):
        """Old data without product_type falls back to product_name."""
        mock_client = MagicMock()

        retry_result = {
            "results": [
                {"product_name": "Mystery Product", "amazon_url": None,
                 "asin": None, "price": None, "rating": None, "review_count": None, "is_match": False},
            ],
            "search_timestamp": "2026-03-10T12:00:00+00:00",
        }

        search_resp = _mock_search_response(text="Some results")
        parse_resp = MagicMock()
        parse_resp.text = json.dumps(retry_result)

        mock_client.models.generate_content.side_effect = [search_resp, parse_resp]

        # No product_type field
        failed_products = [
            {"product_name": "Mystery Product", "amazon_search_query": "mystery product xyz"},
        ]

        _retry_failed_products(mock_client, failed_products)

        first_call = mock_client.models.generate_content.call_args_list[0]
        prompt = first_call.kwargs["contents"]
        assert "Mystery Product" in prompt

    def test_retry_merges_correctly(self):
        """Failed products are replaced at the correct indices after retry."""
        # Products: A (match), B (fail), C (match), D (fail)
        initial_result = {
            "results": [
                {"product_name": "A", "amazon_url": "https://www.amazon.com/dp/B00AAAAAAA",
                 "asin": "B00AAAAAAA", "price": "$10", "rating": 4.5, "review_count": 100, "is_match": True},
                {"product_name": "B", "amazon_url": None,
                 "asin": None, "price": None, "rating": None, "review_count": None, "is_match": False},
                {"product_name": "C", "amazon_url": "https://www.amazon.com/dp/B00CCCCCCC",
                 "asin": "B00CCCCCCC", "price": "$30", "rating": 4.0, "review_count": 200, "is_match": True},
                {"product_name": "D", "amazon_url": None,
                 "asin": None, "price": None, "rating": None, "review_count": None, "is_match": False},
            ],
            "search_timestamp": "2026-03-10T12:00:00+00:00",
        }
        retry_result = {
            "results": [
                {"product_name": "B", "amazon_url": "https://www.amazon.com/dp/B00BBBBBB",
                 "asin": "B00BBBBBB", "price": "$20", "rating": 3.5, "review_count": 30, "is_match": True},
                {"product_name": "D", "amazon_url": "https://www.amazon.com/dp/B00DDDDDD",
                 "asin": "B00DDDDDD", "price": "$40", "rating": 4.2, "review_count": 80, "is_match": True},
            ],
            "search_timestamp": "2026-03-10T12:01:00+00:00",
        }

        products = [
            {"product_name": "A", "product_type": "widget a", "amazon_search_query": "widget a"},
            {"product_name": "B", "product_type": "gadget b", "amazon_search_query": "gadget b"},
            {"product_name": "C", "product_type": "tool c", "amazon_search_query": "tool c"},
            {"product_name": "D", "product_type": "thing d", "amazon_search_query": "thing d"},
        ]

        search_resp1 = _mock_search_response(text="Initial search results")
        parse_resp1 = MagicMock()
        parse_resp1.text = json.dumps(initial_result)
        retry_search_resp = _mock_search_response(text="Retry results")
        retry_parse_resp = MagicMock()
        retry_parse_resp.text = json.dumps(retry_result)

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            search_resp1, parse_resp1, retry_search_resp, retry_parse_resp,
        ]

        with patch("amazon_searcher._create_client", return_value=mock_client):
            result = search_amazon_products("fake_key", products)

        # All 4 should now be matched
        assert all(r["is_match"] for r in result["results"])
        # Check indices are correct
        assert result["results"][0]["asin"] == "B00AAAAAAA"
        assert result["results"][1]["asin"] == "B00BBBBBB"
        assert result["results"][2]["asin"] == "B00CCCCCCC"
        assert result["results"][3]["asin"] == "B00DDDDDD"

    def test_retry_still_fails_gracefully(self):
        """If retry also fails, the product keeps is_match=False."""
        initial_result = {
            "results": [
                {"product_name": "Obscure Product", "amazon_url": None,
                 "asin": None, "price": None, "rating": None, "review_count": None, "is_match": False},
            ],
            "search_timestamp": "2026-03-10T12:00:00+00:00",
        }
        retry_result = {
            "results": [
                {"product_name": "Obscure Product", "amazon_url": None,
                 "asin": None, "price": None, "rating": None, "review_count": None, "is_match": False},
            ],
            "search_timestamp": "2026-03-10T12:01:00+00:00",
        }

        search_resp1 = _mock_search_response(text="Nothing found")
        parse_resp1 = MagicMock()
        parse_resp1.text = json.dumps(initial_result)
        retry_search = _mock_search_response(text="Still nothing")
        retry_parse = MagicMock()
        retry_parse.text = json.dumps(retry_result)

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            search_resp1, parse_resp1, retry_search, retry_parse,
        ]

        with patch("amazon_searcher._create_client", return_value=mock_client):
            result = search_amazon_products("fake_key", [
                {"product_name": "Obscure Product", "product_type": "obscure thing",
                 "amazon_search_query": "obscure thing xyz"},
            ])

        assert result["results"][0]["is_match"] is False
        assert result["results"][0]["amazon_url"] is None

    def test_retry_post_processes_urls(self):
        """Retry results also get URL normalization and ASIN extraction."""
        initial_result = {
            "results": [
                {"product_name": "Product X", "amazon_url": None,
                 "asin": None, "price": None, "rating": None, "review_count": None, "is_match": False},
            ],
            "search_timestamp": "2026-03-10T12:00:00+00:00",
        }
        # Retry returns a long-form URL that needs normalization
        retry_result = {
            "results": [
                {"product_name": "Product X",
                 "amazon_url": "https://www.amazon.com/Some-Product-Name/dp/B00XXXXXXX/ref=sr_1_1",
                 "asin": None, "price": "$15", "rating": 4.3, "review_count": 500, "is_match": True},
            ],
            "search_timestamp": "2026-03-10T12:01:00+00:00",
        }

        search_resp1 = _mock_search_response(text="Initial")
        parse_resp1 = MagicMock()
        parse_resp1.text = json.dumps(initial_result)
        retry_search = _mock_search_response(text="Found it")
        retry_parse = MagicMock()
        retry_parse.text = json.dumps(retry_result)

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            search_resp1, parse_resp1, retry_search, retry_parse,
        ]

        with patch("amazon_searcher._create_client", return_value=mock_client):
            result = search_amazon_products("fake_key", [
                {"product_name": "Product X", "product_type": "gadget x",
                 "amazon_search_query": "gadget x special"},
            ])

        assert result["results"][0]["is_match"] is True
        assert result["results"][0]["amazon_url"] == "https://www.amazon.com/dp/B00XXXXXXX"
        assert result["results"][0]["asin"] == "B00XXXXXXX"
