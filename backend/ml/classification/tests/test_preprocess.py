"""
Prétraitement numpy de l'inférence (runtime ONNX, sans PyTorch).
"""

import numpy as np
from PIL import Image

from ml.classification.classifier_bioclip import preprocess_batch


def _images() -> list[Image.Image]:
    rng = np.random.default_rng(0)
    sizes = [(224, 224), (640, 480), (300, 800), (97, 61), (1, 1)]
    images = [Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)) for w, h in sizes]
    grad = np.linspace(0, 255, 256 * 256 * 3).reshape(256, 256, 3).astype(np.uint8)
    images.append(Image.fromarray(grad))
    images.append(Image.fromarray(grad[..., 0]))                 # niveaux de gris
    images.append(Image.fromarray(grad).convert("RGBA"))        # canal alpha
    images.append(Image.fromarray(grad).convert("P"))           # palette
    return images


def test_preprocess_batch_shape_and_bad_image():
    out = preprocess_batch(_images()[:2] + [None])
    assert out.shape == (3, 3, 224, 224) and out.dtype == np.float32
    assert not out[2].any()          # image illisible → tenseur nul (comportement historique)


def test_preprocess_box_only_uses_the_detected_area():
    # moitié gauche noire, moitié droite blanche : la boîte sur la moitié droite
    # doit donner un tenseur « tout blanc », sans créer de crop.
    arr = np.zeros((100, 200, 3), dtype=np.uint8)
    arr[:, 100:] = 255
    img = Image.fromarray(arr)
    white = preprocess_batch([Image.new("RGB", (10, 10), "white")])[0]
    out = preprocess_batch([img], boxes=[(110, 10, 190, 90)])[0]
    np.testing.assert_allclose(out, white, atol=1e-5)
    # même résultat que l'ancien chemin crop() + resize() pour une boîte entière
    np.testing.assert_allclose(out, preprocess_batch([img.crop((110, 10, 190, 90))])[0], atol=1e-5)
