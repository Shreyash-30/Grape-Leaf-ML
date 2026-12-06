from dataclasses import dataclass


@dataclass
class ExperimentConfig:
    experiment_name: str
    model_name: str
    learning_rate: float = 1e-4
    dense_units: int = 256
    fusion_dense_units: int = 512
    dropout: float = 0.5
    trainable_backbone_layers: int = 0
    hybrid_fusion: str = "cross_attention"
