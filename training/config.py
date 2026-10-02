import os

class Config:
    DATASET_ROOT = r"c:\Projects\Grape-leaf-ml\datasets\GLVID"
    TRAIN_MANIFEST = r"c:\Projects\Grape-leaf-ml\dataset\manifests\train.csv"
    VAL_MANIFEST = r"c:\Projects\Grape-leaf-ml\dataset\manifests\validation.csv"
    TEST_MANIFEST = r"c:\Projects\Grape-leaf-ml\dataset\manifests\internal_test.csv"
    
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    
    CLASS_MAPPING = {
        'Black Rot': 0,
        'ESCA': 1,
        'Leaf Blight': 2,
        'Healthy': 3
    }
    REVERSE_CLASS_MAPPING = {v: k for k, v in CLASS_MAPPING.items()}
    NUM_CLASSES = 4
    
    SEED = 42
    MAX_EPOCHS = 15
    ES_PATIENCE = 7
    LR_PATIENCE = 4
    FINE_TUNE_LAYERS = 20
    
    EXPERIMENTS_DIR = r"c:\Projects\Grape-leaf-ml\experiments"
