import argparse
import json
import logging
import time
import polars as pl
from datetime import datetime
from pathlib import Path
import yaml
import requests
import tempfile
import onnxruntime as ort
from .detector import ImageResult, detect_images, load_session, open_image
from .model_loader import load_model_weights
from .utils.logger import setup_logger
from biolit.s3 import create_s3_client, s3_bucket_name, upload_image_s3

import structlog
LOGGER = structlog.get_logger()

_LOGGER_NAME = "biolit.crop_inference"


def load_config(config_path: str = "config.yaml") -> dict:
    path = Path(config_path)
    LOGGER.info(path)
    if not path.exists():
        raise FileNotFoundError(f"Config introuvable : {path}")
    with open(path) as f:
        return yaml.safe_load(f)


def load_model(cfg: dict) -> ort.InferenceSession:
    return load_session(load_model_weights(cfg))


def run_inference(model: ort.InferenceSession, input_path: str, cfg: dict) -> list[ImageResult]:
    return detect_images(model, input_path, conf=cfg["inference"]["conf"])


def bbox_pixels(r: ImageResult) -> dict:
    """Boîte détectée en pixels entiers de l'image originale (comme le faisait img.crop),
    avec la taille de l'original : c'est tout ce qu'il faut pour retrouver le crop."""
    x1, y1, x2, y2 = (round(c) for c in r.detection.bbox_xyxy)
    height, width = r.orig_shape
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "orig_width": width, "orig_height": height}


def build_manifest(results: list[ImageResult], run_name: str, output_dir: str) -> list:
    """Manifeste local (CLI) : image source + coordonnées, aucun crop écrit sur disque."""
    logger = logging.getLogger(_LOGGER_NAME)
    run_path = Path(output_dir) / run_name
    run_path.mkdir(parents=True, exist_ok=True)

    manifest = [
        {
            "source_image": r.path,
            "class_id": r.detection.class_id,
            "class_name": r.detection.class_name,
            "confidence": round(r.detection.confidence, 4),
            **bbox_pixels(r),
        }
        for r in results
        if r.detection is not None
    ]

    manifest_path = run_path / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info("%d détections → %s", len(manifest), manifest_path)
    return manifest

def build_manifest_s3(results: list[ImageResult], run_name: str, client, bucket: str) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """
    Envoie sur S3 l'image ORIGINALE (redressée) de chaque observation ; le crop n'est
    jamais créé : seules ses coordonnées (x1, y1, x2, y2, en pixels de l'original) sont
    gardées.

    Retourne :
        df_crops     : une ligne par détection (path_s3 = image originale + bbox)
        df_no_crops  : une ligne par image sans détection
        images       : { id_crops → image originale PIL } pour la classification
    """
    rows = []
    rows_no_crops = []
    images = {}

    for r in results:
        source_stem = Path(r.path).stem
        img = open_image(r.path)

        # -------------------------
        # CASE 1 : NO CROPS
        # -------------------------
        if r.detection is None:
            object_name = f"{run_name}/no_crops/{source_stem}.jpg"
            upload_image_s3(
                client=client,
                pil_img=img,
                bucket_name=bucket,
                object_name=object_name,
            )

            rows_no_crops.append({
                "run_name": run_name,
                "id_observation": source_stem,
                "path_s3": f"s3://{bucket}/{object_name}",
            })

        # -------------------------
        # CASE 2 : CROPS (original + coordonnées)
        # -------------------------
        else:
            cls_name = r.detection.class_name
            id_crops = f"{source_stem}_{cls_name}"
            object_name = f"{run_name}/originals/{source_stem}.jpg"

            upload_image_s3(
                client=client,
                pil_img=img,
                bucket_name=bucket,
                object_name=object_name,
            )

            images[id_crops] = img

            rows.append({
                "run_name": run_name,
                "id_observation": source_stem,
                "id_crops": id_crops,
                "regne": cls_name,
                "confiance": round(r.detection.confidence, 4),
                "path_s3": f"s3://{bucket}/{object_name}",
                **bbox_pixels(r),
            })

    return pl.DataFrame(rows), pl.DataFrame(rows_no_crops), images

def print_results(results: list[ImageResult]) -> None:
    logger = logging.getLogger(_LOGGER_NAME)
    for r in results:
        logger.info("[%s] — %d détection(s)", r.path, r.detection is not None)
        if r.detection is not None:
            logger.info("  → %s : %.2f", r.detection.class_name, r.detection.confidence)


def run_predict(source: str, config_path: str, run_name: str, log_level: str = "INFO"):
    try:
        cfg = load_config(config_path)
    except FileNotFoundError:
        logging.basicConfig()
        logging.getLogger(_LOGGER_NAME).error(
            "Fichier de config introuvable : %s", config_path, exc_info=True
        )
        raise

    log_dir = Path(cfg["inference"]["save_dir"]) / run_name
    logger = setup_logger(_LOGGER_NAME, log_dir=str(log_dir), level=log_level)

    logger.info(
        "Démarrage run=%s | source=%s | conf=%.2f | max_det=1",
        run_name, source, cfg["inference"]["conf"],
    )

    t0 = time.perf_counter()

    try:
        model = load_model(cfg)
    except Exception:
        logger.error("Impossible de charger le modèle", exc_info=True)
        raise

    try:
        results = run_inference(model, source, cfg)
    except Exception:
        logger.error("Erreur pendant l'inférence sur '%s'", source, exc_info=True)
        raise

    print_results(results)

    try:

        df_crops, df_no_crops, images = build_manifest_s3(
            results,
            run_name=run_name,
            client=create_s3_client(),
            bucket=s3_bucket_name(),
        )
    except Exception:
        logger.error("Erreur lors de la construction du manifeste", exc_info=True)
        raise

    elapsed = time.perf_counter() - t0
    logger.info(
        "Run terminé | images=%d | crops=%d | durée=%.2fs",
        len(results), len(df_crops), elapsed,
    )
    return df_crops, df_no_crops, images

def download_all_images(df, tmp_dir: str):
    tmp_dir = Path(tmp_dir)
    paths = []

    for row in df.to_dicts():
        id_obs = row["id_observation"]
        url = row["photos"]

        file_path = tmp_dir / f"{id_obs}.jpg"

        response = requests.get(url,stream=True)
        # response = requests.get(url, stream=True)
        response.raise_for_status()

        with open(file_path, "wb") as f:
            for chunk in response.iter_content(1024 * 1024):
                f.write(chunk)

        paths.append(str(file_path))

    return paths


def flow_ml_crops(df: pl.DataFrame, config: Path, run_name: str) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    with tempfile.TemporaryDirectory() as tmp_dir:
        download_all_images(df, tmp_dir)
        df_crops, df_no_crops, images = run_predict(
            source=tmp_dir,
            config_path=config,
            run_name=run_name
        )
    return df_crops, df_no_crops, images

def main():
    parser = argparse.ArgumentParser(description="Inférence ONNX Biolit — crop + manifeste")
    parser.add_argument("--source", required=True, help="image ou dossier d'images")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Niveau de log pour la console",
    )
    args = parser.parse_args()

    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")

    try:
        cfg = load_config(args.config)
    except FileNotFoundError:
        logging.basicConfig()
        logging.getLogger(_LOGGER_NAME).error(
            "Fichier de config introuvable : %s", args.config, exc_info=True
        )
        raise

    log_dir = Path(cfg["inference"]["save_dir"]) / run_name
    logger = setup_logger(_LOGGER_NAME, log_dir=str(log_dir), level=args.log_level)

    logger.info(
        "Démarrage run=%s | source=%s | conf=%.2f | max_det=1",
        run_name, args.source, cfg["inference"]["conf"],
    )

    t0 = time.perf_counter()

    try:
        model = load_model(cfg)
    except Exception:
        logger.error("Impossible de charger le modèle", exc_info=True)
        raise

    try:
        results = run_inference(model, args.source, cfg)
    except Exception:
        logger.error("Erreur pendant l'inférence sur '%s'", args.source, exc_info=True)
        raise

    print_results(results)

    try:
        manifest = build_manifest(results, run_name, cfg["inference"]["save_dir"])
    except Exception:
        logger.error("Erreur lors de la construction du manifeste", exc_info=True)
        raise

    elapsed = time.perf_counter() - t0
    logger.info(
        "Run terminé | images=%d | crops=%d | durée=%.2fs",
        len(results), len(manifest), elapsed,
    )


if __name__ == "__main__":
    main()
