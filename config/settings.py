import os
from pathlib import Path
from typing import List, Dict, Any

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DATA_GENERATION = {
    "start_date": "2020-01-01",
    "end_date": "2023-12-31",
    "freq": "H",
    "random_seed": 42,
}

FEATURES = {
    "meteorological": ["temperature", "humidity", "wind_speed", "solar_radiation"],
    "calendar": ["hour", "day_of_week", "month", "is_weekend"],
    "holiday": ["is_holiday"],
    "lag_features": ["load_lag_1h", "load_lag_24h", "load_lag_7d"],
}

QUANTILES = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]

MODEL_PARAMS = {
    "lightgbm": {
        "objective": "quantile",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "random_state": 42,
    },
    "gbr": {
        "n_estimators": 100,
        "max_depth": 5,
        "learning_rate": 0.1,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "random_state": 42,
    },
    "dbn": {
        "hidden_layers": [128, 64, 32],
        "learning_rate": 0.001,
        "batch_size": 64,
        "epochs": 100,
        "dropout_rate": 0.2,
        "random_state": 42,
    },
}

EVALUATION = {
    "test_size": 0.2,
    "validation_size": 0.1,
    "coverage_quantiles": [(0.05, 0.95), (0.1, 0.9), (0.25, 0.75)],
}

EXTREME_WEATHER = {
    "temperature_threshold_high": 35,
    "temperature_threshold_low": -5,
    "humidity_threshold_high": 90,
    "wind_speed_threshold_high": 15,
}
