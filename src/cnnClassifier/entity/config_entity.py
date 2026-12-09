from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir: Path
    source_URL: str
    local_data_file: Path
    unzip_dir: Path
    source_data_dir: Path
    split_dir: Path
    params_test_size: float
    params_seed: int


@dataclass(frozen=True)
class PrepareBaseModelConfig:
    root_dir: Path
    base_model_path: Path
    updated_base_model_path: Path
    params_image_size: list
    params_learning_rate: float
    params_include_top: bool
    params_weights: str
    params_classes: int


@dataclass(frozen=True)
class TrainingConfig:
    root_dir: Path
    trained_model_path: Path
    class_names_path: Path
    history_path: Path
    updated_base_model_path: Path
    training_data: Path
    params_epochs: int
    params_batch_size: int
    params_is_augmentation: bool
    params_image_size: list
    params_learning_rate: float
    params_validation_split: float
    params_seed: int


@dataclass(frozen=True)
class EvaluationConfig:
    path_of_model: Path
    class_names_path: Path
    test_data: Path
    scores_path: Path
    confusion_matrix_path: Path
    params_image_size: list
    params_batch_size: int
