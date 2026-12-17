"""Пути проекта, независимые от текущего рабочего каталога."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
REFERENCE_DIR = PROJECT_ROOT / "data" / "reference"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MAPS_DIR = PROJECT_ROOT / "output" / "maps"
METRICS_DIR = PROJECT_ROOT / "output" / "metrics"
MODELS_DIR = PROJECT_ROOT / "output" / "models"
PDF_DIR = PROJECT_ROOT / "output" / "pdf"
