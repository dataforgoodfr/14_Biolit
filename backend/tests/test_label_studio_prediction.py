"""Pré-annotation Label Studio : boîte en pixels → pourcentages de l'image originale."""

import pytest

from biolit.label_studio import prediction_bbox


def test_prediction_bbox_converts_pixels_to_percent():
    row = {"x1": 100, "y1": 50, "x2": 300, "y2": 200,
           "orig_width": 400, "orig_height": 200, "confiance_yolo": 0.9}
    [pred] = prediction_bbox(row)
    [result] = pred["result"]
    assert result["from_name"] == "bbox" and result["to_name"] == "image"
    assert (result["original_width"], result["original_height"]) == (400, 200)
    assert result["value"] == pytest.approx(
        {"x": 25, "y": 25, "width": 50, "height": 75, "rotation": 0})
    assert pred["score"] == 0.9


def test_prediction_bbox_without_coordinates_is_empty():
    assert prediction_bbox({"x1": None}) == []
    assert prediction_bbox({}) == []
