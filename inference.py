"""VGG19 inference and decoded image validation."""
from io import BytesIO
from threading import Lock

import numpy as np
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename


FORMATS = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG"}
IMAGE_SIZE = (224, 224)


class UploadError(ValueError):
    """An upload problem that the user can correct."""


def read_upload(file, max_bytes, max_pixels):
    if file is None or not file.filename:
        raise UploadError("Choose a leaf image first.")

    extension = file.filename.rpartition(".")[2].lower()
    if "." not in file.filename or extension not in FORMATS:
        raise UploadError("Choose a JPG, JPEG, or PNG image.")

    stem = secure_filename(file.filename.rsplit(".", 1)[0])[:120] or "leaf"
    filename = f"{stem}.{extension}"
    data = file.stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise UploadError("The image exceeds the 5 MB limit.")

    try:
        with Image.open(BytesIO(data)) as image:
            if image.format != FORMATS[extension]:
                raise UploadError("The image format does not match the filename. Export it as JPG or PNG.")
            if image.width * image.height > max_pixels:
                raise UploadError("The image is too large to decode. Reduce its dimensions and try again.")
            if getattr(image, "n_frames", 1) != 1:
                raise UploadError("Choose a single-frame leaf image.")
            image.verify()
        with Image.open(BytesIO(data)) as image:
            return filename, image.convert("RGB")
    except Image.DecompressionBombError as error:
        raise UploadError("The image is too large to decode. Reduce its dimensions and try again.") from error
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        if isinstance(error, UploadError):
            raise
        raise UploadError("The image is unreadable. Choose a valid JPG or PNG file.") from error


def make_preview(image):
    """Create the stored display image after inference, stripping upload metadata."""
    preview = image.copy()
    preview.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    preview.save(buffer, format="JPEG", quality=88, optimize=True)
    return buffer.getvalue()


def preprocess_image(image):
    from tensorflow.keras.applications.vgg19 import preprocess_input

    # Match the original RGB conversion, Pillow resize defaults and VGG19 transform.
    image = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.array(image, dtype=np.float32)
    return preprocess_input(np.expand_dims(array, axis=0))


class Predictor:
    def __init__(self, path, classes):
        self.path = path
        self.classes = classes
        self.model = None
        self._load_lock = Lock()

    def load(self):
        from tensorflow.keras.models import load_model

        with self._load_lock:
            if self.model is None:
                model = load_model(self.path, compile=False)
                if model.output_shape[-1] != len(self.classes):
                    raise ValueError("Model output size does not match the class mapping.")
                self.model = model
        return self.model

    def predict(self, image):
        model = self.load()
        # Call the model directly for a single image to avoid setting up a
        # prediction dataset and tracing a prediction graph on the first upload.
        scores = model(preprocess_image(image), training=False).numpy()[0]
        if not np.all(np.isfinite(scores)) or np.any(scores < 0) or np.any(scores > 1):
            raise ValueError("The model returned invalid confidence scores.")
        return [
            {"name": self.classes[int(index)], "confidence": round(float(scores[index]) * 100, 2)}
            for index in np.argsort(scores)[-3:][::-1]
        ]
