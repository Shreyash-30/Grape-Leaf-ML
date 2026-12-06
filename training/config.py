from pathlib import Path


# Project root
# config.py is inside: Grape-leaf-ml/training/
# Therefore parent.parent = Grape-leaf-ml/
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Config:

    # ============================================================
    # DATASET
    # ============================================================

    DATASET_ROOT = PROJECT_ROOT / "dataset" / "grape_24k_fixed"


    # ============================================================
    # IMAGE / DATA LOADER
    # ============================================================

    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32

    # ============================================================
    # CLASSES
    # ============================================================

    CLASS_MAPPING = {
        "Black Rot": 0,
        "ESCA": 1,
        "Leaf Blight": 2,
        "Healthy": 3,
    }

    REVERSE_CLASS_MAPPING = {
        v: k for k, v in CLASS_MAPPING.items()
    }

    NUM_CLASSES = 4

    # ============================================================
    # REPRODUCIBILITY
    # ============================================================

    SEED = 42

    # ============================================================
    # TRAINING
    # ============================================================

    MAX_EPOCHS = 15
    ES_PATIENCE = 7
    LR_PATIENCE = 4

    # ============================================================
    # OUTPUT
    # ============================================================

    EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
