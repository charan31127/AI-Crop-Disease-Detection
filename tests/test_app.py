"""Route and persistence checks using a temporary database."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from app import create_app
from storage import get_db


DISEASE = "Tomato___Late_blight"
HEALTHY = "Tomato___healthy"
ALTERNATIVE = "Tomato___Early_blight"


def fixture_image(format="PNG"):
    buffer = BytesIO()
    Image.new("RGB", (80, 60), "#429147").save(buffer, format=format)
    return buffer.getvalue()


class WorkspaceTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.config = {"TESTING": True, "DATABASE": Path(temp.name) / "test.sqlite3"}
        self.app = create_app(self.config)
        self.client = self.app.test_client()
        self.client.get("/analyze")
        with self.client.session_transaction() as session:
            self.token = session["csrf_token"]
        self.image = fixture_image()

    def totals(self):
        with self.app.app_context():
            return get_db().execute(
                "SELECT COUNT(*), COALESCE(SUM(is_healthy), 0) FROM predictions"
            ).fetchone()[:]

    def submit(self, data=None, route="/analyze", async_upload=True, **fields):
        values = {"csrf_token": self.token, "file": (BytesIO(self.image), "leaf.png")}
        if data is not None:
            values["file"] = data
        values.update(fields)
        headers = {"X-CropLens-Upload": "1"} if async_upload else {}
        response = self.client.post(route, data=values, headers=headers)
        response.request.environ["wsgi.input"].close()
        return response

    def prediction(self, filename="leaf.png", healthy=False, route="/analyze", async_upload=True):
        names = (HEALTHY, DISEASE, ALTERNATIVE) if healthy else (DISEASE, HEALTHY, ALTERNATIVE)
        scores = (90.00, 7.00, 2.00) if healthy else (50.57, 32.50, 15.00)
        results = [{"name": name, "confidence": score} for name, score in zip(names, scores)]
        with patch.object(self.app.extensions["predictor"], "predict", return_value=results):
            return self.submit((BytesIO(self.image), filename), route=route, async_upload=async_upload)

    def test_empty_dashboard_and_38_categories(self):
        self.assertIn(b"No leaf analyses yet", self.client.get("/").data)
        page = self.client.get("/library")
        self.assertEqual(page.data.count(b'data-category='), 38)
        self.assertEqual(self.totals(), (0, 0))

    def test_library_filters_and_deep_links(self):
        page = self.client.get("/library", query_string={"q": "tomato blight", "kind": "issue"})
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.data.count(b'data-category='), 2)
        page = self.client.get("/library", query_string={"crop": "Strawberry", "kind": "healthy"})
        self.assertEqual(page.data.count(b'data-category='), 1)
        self.assertIn(b"Visual reference class", page.data)
        page = self.client.get("/library", query_string={"category": "Strawberry___Leaf_scorch"})
        self.assertEqual(page.data.count(b'data-category='), 38)
        self.assertIn(b"Diplocarpon earlianum", page.data)
        self.assertIn(b"Similar symptoms", page.data)
        self.assertIn(b"No categories match", self.client.get("/library?q=unknown+category").data)

    def test_prediction_image_details_and_pdf(self):
        response = self.prediction("my_leaf.png")
        self.assertEqual(response.status_code, 201)
        url = response.json["url"]
        page = self.client.get(url)
        self.assertEqual(page.status_code, 200)
        for content in (b"Late blight", b"50.57%", b"Low-confidence prediction",
                        b"Common symptoms", b"Recommended management", b"Top 3 predictions"):
            self.assertIn(content, page.data)
        self.assertEqual(page.data.count(b'<progress max="100"'), 3)
        self.assertIn(b"/library?category=Tomato___Late_blight#category-profile", page.data)
        image = self.client.get(url + "/image")
        self.assertEqual(image.content_type, "image/jpeg")
        self.assertEqual(image.headers["Cache-Control"], "no-store")
        with Image.open(BytesIO(image.data)) as saved:
            self.assertEqual(saved.size, (80, 60))
        pdf = self.client.get(url + "/report.pdf")
        self.assertEqual(pdf.content_type, "application/pdf")
        self.assertIn("attachment", pdf.headers["Content-Disposition"])
        self.assertTrue(pdf.data.startswith(b"%PDF"))
        self.assertEqual(self.totals(), (1, 0))
        self.client.get(url)
        self.assertEqual(self.totals(), (1, 0))

    def test_legacy_root_post_without_javascript(self):
        response = self.prediction("healthy.png", healthy=True, route="/", async_upload=False)
        self.assertEqual(response.status_code, 303)
        result = self.client.get(response.location)
        self.assertNotIn(b"Low-confidence prediction", result.data)
        self.assertEqual(self.totals(), (1, 1))

    def test_search_filters_and_persistence(self):
        self.prediction("old.png")
        healthy = self.prediction("new.png", healthy=True).json["url"]
        self.prediction("100%_leaf.png")
        history = self.client.get("/history", query_string={"q": "NEW", "crop": "Tomato", "category": HEALTHY})
        self.assertIn(b"new.png", history.data)
        self.assertNotIn(b"old.png", history.data)
        self.assertIn(b"No results match", self.client.get("/history", query_string={"q": "needle_%"}).data)
        home = self.client.get("/").data
        self.assertIn(b'data-healthy="1" data-disease="2"', home)
        restarted = create_app(self.config).test_client()
        self.assertIn(b"new.png", restarted.get(healthy).data)

    def test_oversized_file_and_request(self):
        too_large = self.submit((BytesIO(b"x" * (5 * 1024 * 1024 + 1)), "big.jpg"))
        self.assertEqual(too_large.status_code, 422)
        request = self.submit((BytesIO(b"x" * (6 * 1024 * 1024)), "big.jpg"))
        self.assertEqual(request.status_code, 413)
        self.assertIn("5 MB", request.json["error"])
        self.assertEqual(self.totals(), (0, 0))

    def test_invalid_images_and_csrf(self):
        for data, filename in ((b"", ""), (b"x", "bad.jpg"), (self.image, "wrong.jpg"),
                               (self.image, "bad.txt"), (b"", "empty.png")):
            with self.subTest(filename=filename):
                response = self.submit((BytesIO(data), filename))
                self.assertEqual(response.status_code, 422)
        self.assertEqual(self.submit(csrf_token="bad").status_code, 400)
        self.assertEqual(self.totals(), (0, 0))

    def test_inference_failure_does_not_create_history(self):
        with patch.object(self.app.extensions["predictor"], "predict", side_effect=RuntimeError("Internal")):
            with self.assertLogs(self.app.logger, level="ERROR"):
                response = self.submit()
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("Internal", response.json["error"])
        self.assertEqual(self.totals(), (0, 0))

    def test_deletion_requires_post_and_removes_image_and_report(self):
        url = self.prediction().json["url"]
        route = url + "/delete"
        self.assertEqual(self.client.get(route).status_code, 200)
        self.assertEqual(self.totals(), (1, 0))
        self.assertEqual(self.client.post(route, data={"csrf_token": "bad"}).status_code, 400)
        response = self.client.post(route, data={"csrf_token": self.token})
        self.assertEqual(response.status_code, 303)
        self.assertEqual(self.totals(), (0, 0))
        for path in (url, url + "/image", url + "/report.pdf"):
            self.assertEqual(self.client.get(path).status_code, 404)
