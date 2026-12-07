"""
build_manifest_s3 : l'image originale est envoyée sur S3 avec les coordonnées de la
boîte ; aucun crop n'est créé. Faux client S3, aucun réseau.
"""

from PIL import Image

from ml.crop_inference.detector import Detection, ImageResult
from ml.crop_inference.predict import build_manifest_s3


class FakeS3:
    def __init__(self):
        self.keys = []

    def put_object(self, Key, **_):
        self.keys.append(Key)


def test_build_manifest_s3_uploads_originals_and_keeps_bbox(tmp_path):
    for name in ["111", "222"]:
        Image.new("RGB", (400, 300)).save(tmp_path / f"{name}.jpg")
    results = [
        ImageResult(str(tmp_path / "111.jpg"), (300, 400),
                    Detection(1, "animal", 0.91234, [10.4, 20.6, 200.2, 150.0])),
        ImageResult(str(tmp_path / "222.jpg"), (300, 400), None),
    ]
    s3 = FakeS3()

    df_crops, df_no_crops, images = build_manifest_s3(results, "run_x", s3, "bucket")

    assert s3.keys == ["run_x/originals/111.jpg", "run_x/no_crops/222.jpg"]
    crop = df_crops.to_dicts()[0]
    assert crop["id_crops"] == "111_animal"
    assert crop["path_s3"] == "s3://bucket/run_x/originals/111.jpg"
    assert (crop["x1"], crop["y1"], crop["x2"], crop["y2"]) == (10, 21, 200, 150)
    assert (crop["orig_width"], crop["orig_height"]) == (400, 300)
    assert images["111_animal"].size == (400, 300)      # l'original, pas un crop
    assert df_no_crops["id_observation"].to_list() == ["222"]
