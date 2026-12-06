"""
Classification taxonomique des crops (point d'entrée du pipeline principal)
==========================================================================
Appelé par pipelines/run.py après la détection YOLO (ml/crop_inference) :

    df_taxonomy = flow_ml_classification(images, df_crops)

Le crop n'est jamais matérialisé : on reçoit l'image originale et les coordonnées
de la boîte (x1, y1, x2, y2) ; seule cette zone est envoyée au modèle.
"""

from typing import Optional

import polars as pl
import structlog
from PIL import Image

from .classifier_infer import load_model, predict_batch

LOGGER = structlog.get_logger()

BBOX_COLUMNS = ["x1", "y1", "x2", "y2", "orig_width", "orig_height"]


def flow_ml_classification(
    images: dict[str, Image.Image],
    df_crops: pl.DataFrame,
    thresholds: Optional[dict] = None,
) -> pl.DataFrame:
    """
    Classification taxonomique
    Args:
        images: dict { id_crops → image ORIGINALE PIL } produit par flow_ml_crops
        df_crops: DataFrame avec colonnes id_crops, id_observation, regne, confiance,
            path_s3 (image originale) et x1, y1, x2, y2 (boîte en pixels de l'original)
        thresholds: surcharge des seuils par niveau (None = seuils calibrés du modèle)

    Retourne:
        DataFrame avec une ligne par crop : infos YOLO + boîte + prédiction taxonomique
    """
    if not images or df_crops.is_empty():
        LOGGER.info("flow_ml_classification: aucun crop à classifier")
        return pl.DataFrame()

    LOGGER.info("flow_ml_classification start", n_crops=len(df_crops))

    model = load_model()

    crops = df_crops.to_dicts()
    images_list = [images[c["id_crops"]] for c in crops]
    boxes = [(c["x1"], c["y1"], c["x2"], c["y2"]) for c in crops]

    results = predict_batch(images_list, model, thresholds=thresholds, boxes=boxes)

    rows = []
    for crop, pred in zip(crops, results):
        rows.append({
            "id_crops": crop["id_crops"],
            "id_observation": crop.get("id_observation"),
            "regne_yolo": crop.get("regne"),
            "confiance_yolo": crop.get("confiance"),
            "path_s3": crop.get("path_s3"),
            **{col: crop.get(col) for col in BBOX_COLUMNS},
            "best_level": pred["best_level"],
            "best_label": pred["best_label"],
            "best_score": pred["best_score"],
            "path": pred["path"],
            "margin": pred["margin"],
            "regne": pred.get("regne"),
            "phylum": pred.get("phylum"),
            "classe": pred.get("classe"),
            "ordre": pred.get("ordre"),
            "famille": pred.get("famille"),
            "species_name": pred.get("species_name"),
        })

    df = pl.DataFrame(rows)
    LOGGER.info("flow_ml_classification done", n_predictions=len(df))
    return df
