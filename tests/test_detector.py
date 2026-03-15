"""Tests for the Gemini-based product detection pipeline."""

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from detector import (
    Product,
    ProductDetection,
    detect_products,
    analyze_reel,
    analyze_all_reels,
    is_detection_complete,
)


@pytest.fixture
def sample_product():
    return {
        "product_name": "CeraVe Moisturizing Cream",
        "brand": "CeraVe",
        "product_type": "moisturizing cream",
        "category": "skincare",
        "description": "A daily moisturizing cream with ceramides for dry skin",
        "claims": ["dermatologist recommended", "restores skin barrier"],
        "amazon_search_query": "CeraVe Moisturizing Cream",
        "confidence": 0.95,
    }


@pytest.fixture
def sample_result(sample_product):
    return {"products": [sample_product]}


@pytest.fixture
def multi_product_result():
    return {
        "products": [
            {
                "product_name": "CeraVe Moisturizing Cream",
                "brand": "CeraVe",
                "product_type": "moisturizing cream",
                "category": "skincare",
                "description": "A daily moisturizing cream",
                "claims": [],
                "amazon_search_query": "CeraVe Moisturizing Cream",
                "confidence": 0.95,
            },
            {
                "product_name": "Revlon One-Step Hair Dryer",
                "brand": "Revlon",
                "product_type": "hair dryer styler",
                "category": "haircare",
                "description": "A volumizing hair dryer and styler",
                "claims": ["salon results at home"],
                "amazon_search_query": "Revlon One-Step Hair Dryer",
                "confidence": 0.90,
            },
            {
                "product_name": "Stanley Quencher Tumbler",
                "brand": "Stanley",
                "product_type": "insulated tumbler",
                "category": "drinkware",
                "description": "An insulated tumbler that keeps drinks cold",
                "claims": [],
                "amazon_search_query": "Stanley Quencher 40oz",
                "confidence": 0.85,
            },
        ]
    }


@pytest.fixture
def reel_dir(tmp_path):
    """Create a temporary reel directory with a fake video."""
    reel = tmp_path / "test_reel"
    reel.mkdir()
    (reel / "video.mp4").write_bytes(b"\x00" * 100)
    return str(reel)


@pytest.fixture
def username_dir(tmp_path):
    """Create a username directory with multiple reel subdirectories."""
    user = tmp_path / "test_user"
    user.mkdir()
    for code in ["reel_a", "reel_b", "reel_c"]:
        reel = user / code
        reel.mkdir()
        (reel / "video.mp4").write_bytes(b"\x00" * 100)
    return str(user)


class TestDetectProducts:
    def test_parses_single_product(self, tmp_path, sample_result):
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        mock_response = MagicMock()
        mock_response.text = json.dumps(sample_result)

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with patch("detector._create_client", return_value=mock_client):
            result = detect_products("fake_key", str(video))

        assert len(result["products"]) == 1
        assert result["products"][0]["product_name"] == "CeraVe Moisturizing Cream"
        assert result["products"][0]["brand"] == "CeraVe"
        assert result["products"][0]["confidence"] == 0.95

    def test_parses_multiple_products(self, tmp_path, multi_product_result):
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        mock_response = MagicMock()
        mock_response.text = json.dumps(multi_product_result)

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with patch("detector._create_client", return_value=mock_client):
            result = detect_products("fake_key", str(video))

        assert len(result["products"]) == 3
        names = [p["product_name"] for p in result["products"]]
        assert "CeraVe Moisturizing Cream" in names
        assert "Revlon One-Step Hair Dryer" in names
        assert "Stanley Quencher Tumbler" in names

    def test_raises_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            detect_products("fake_key", "/nonexistent/video.mp4")

    def test_raises_on_invalid_json(self, tmp_path):
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        mock_response = MagicMock()
        mock_response.text = "not valid json at all"

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with patch("detector._create_client", return_value=mock_client):
            with pytest.raises(ValueError, match="invalid JSON"):
                detect_products("fake_key", str(video))

    def test_uses_files_api_for_large_videos(self, tmp_path, sample_result):
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * (25 * 1024 * 1024))  # 25 MB

        mock_response = MagicMock()
        mock_response.text = json.dumps(sample_result)

        mock_uploaded = MagicMock()
        mock_client = MagicMock()
        mock_client.files.upload.return_value = mock_uploaded
        mock_client.models.generate_content.return_value = mock_response

        with patch("detector._create_client", return_value=mock_client):
            result = detect_products("fake_key", str(video))

        mock_client.files.upload.assert_called_once_with(file=str(video))
        assert len(result["products"]) == 1

    def test_empty_products_list(self, tmp_path):
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        mock_response = MagicMock()
        mock_response.text = json.dumps({"products": []})

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with patch("detector._create_client", return_value=mock_client):
            result = detect_products("fake_key", str(video))

        assert result["products"] == []


class TestAnalyzeReel:
    def test_skips_when_no_video(self, tmp_path):
        reel = tmp_path / "empty_reel"
        reel.mkdir()
        result = analyze_reel(str(reel), "fake_key")
        assert result is None

    def test_skips_when_already_complete(self, reel_dir, sample_result):
        output = os.path.join(reel_dir, "products.json")
        with open(output, "w") as f:
            json.dump(sample_result, f)

        result = analyze_reel(reel_dir, "fake_key")
        assert result is None

    def test_saves_result(self, reel_dir, sample_result):
        mock_response = MagicMock()
        mock_response.text = json.dumps(sample_result)

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with patch("detector._create_client", return_value=mock_client):
            result = analyze_reel(reel_dir, "fake_key")

        assert len(result["products"]) == 1
        assert result["products"][0]["product_name"] == "CeraVe Moisturizing Cream"

        output_path = os.path.join(reel_dir, "products.json")
        assert os.path.exists(output_path)
        with open(output_path) as f:
            saved = json.load(f)
        assert saved == sample_result

    def test_returns_none_on_api_failure(self, reel_dir):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = Exception("API error")

        with patch("detector._create_client", return_value=mock_client):
            result = analyze_reel(reel_dir, "fake_key")

        assert result is None
        assert not os.path.exists(os.path.join(reel_dir, "products.json"))


class TestAnalyzeAllReels:
    def test_processes_all_reels(self, username_dir, sample_result):
        mock_response = MagicMock()
        mock_response.text = json.dumps(sample_result)

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with patch("detector._create_client", return_value=mock_client):
            analyze_all_reels(username_dir, "fake_key")

        for code in ["reel_a", "reel_b", "reel_c"]:
            output = os.path.join(username_dir, code, "products.json")
            assert os.path.exists(output)

    def test_skips_already_processed(self, username_dir, sample_result):
        with open(os.path.join(username_dir, "reel_a", "products.json"), "w") as f:
            json.dump(sample_result, f)

        mock_response = MagicMock()
        mock_response.text = json.dumps(sample_result)

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with patch("detector._create_client", return_value=mock_client):
            analyze_all_reels(username_dir, "fake_key")

        assert mock_client.models.generate_content.call_count == 2

    def test_handles_nonexistent_directory(self):
        analyze_all_reels("/nonexistent/dir", "fake_key")


class TestIsDetectionComplete:
    def test_false_when_no_products_json(self, tmp_path):
        assert not is_detection_complete(str(tmp_path))

    def test_true_when_products_json_exists(self, tmp_path):
        with open(tmp_path / "products.json", "w") as f:
            json.dump({}, f)
        assert is_detection_complete(str(tmp_path))


class TestSchemas:
    def test_product_validates(self):
        data = Product(
            product_name="Test",
            brand=None,
            product_type="test gadget",
            category="test",
            description="A test product",
            claims=[],
            amazon_search_query="test product",
            confidence=0.5,
        )
        assert data.product_name == "Test"
        assert data.brand is None
        assert data.product_type == "test gadget"

    def test_product_type_field_validates(self):
        data = Product(
            product_name="Egg Separator",
            product_type="egg separator",
            category="kitchen",
            description="Separates egg whites from yolks",
            amazon_search_query="egg separator ceramic",
            confidence=0.9,
        )
        assert data.product_type == "egg separator"

    def test_product_type_required(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            Product(
                product_name="Test",
                category="test",
                description="A test",
                amazon_search_query="test",
                confidence=0.5,
            )

    def test_confidence_bounds(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            Product(
                product_name="Test",
                product_type="test gadget",
                category="test",
                description="A test",
                amazon_search_query="test",
                confidence=1.5,
            )

    def test_product_detection_wrapper(self):
        det = ProductDetection(products=[
            Product(
                product_name="A",
                product_type="gadget a",
                category="cat",
                description="desc",
                amazon_search_query="A",
                confidence=0.9,
            ),
            Product(
                product_name="B",
                product_type="gadget b",
                category="cat",
                description="desc",
                amazon_search_query="B",
                confidence=0.8,
            ),
        ])
        assert len(det.products) == 2

    def test_empty_products_list_valid(self):
        det = ProductDetection(products=[])
        assert det.products == []
