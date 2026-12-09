import json
from pathlib import Path

import tensorflow as tf

from cnnClassifier import logger
from cnnClassifier.entity.config_entity import TrainingConfig
from cnnClassifier.components.data_utils import (
    build_augmentation,
    load_image_dataset,
    prepare,
)


class Training:
    def __init__(self, config: TrainingConfig):
        self.config = config

    def get_base_model(self):
        self.model = tf.keras.models.load_model(self.config.updated_base_model_path)
        # Recompile so training always starts with a fresh optimizer state.
        self.model.compile(
            optimizer=tf.keras.optimizers.SGD(learning_rate=self.config.params_learning_rate),
            loss=tf.keras.losses.CategoricalCrossentropy(),
            metrics=["accuracy"],
        )

    def train_valid_generator(self):
        """Splits the training images into training and validation subsets."""
        common = dict(
            directory=self.config.training_data,
            image_size=self.config.params_image_size,
            batch_size=self.config.params_batch_size,
            seed=self.config.params_seed,
            validation_split=self.config.params_validation_split,
        )
        train_ds = load_image_dataset(subset="training", **common)
        valid_ds = load_image_dataset(subset="validation", **common)

        self.class_names = list(train_ds.class_names)
        logger.info(f"Classes: {self.class_names}")

        augmentation = (
            build_augmentation(self.config.params_seed)
            if self.config.params_is_augmentation
            else None
        )
        self.train_ds = prepare(train_ds, augmentation=augmentation)
        self.valid_ds = prepare(valid_ds)

    def train(self):
        history = self.model.fit(
            self.train_ds,
            validation_data=self.valid_ds,
            epochs=self.config.params_epochs,
        )

        self.save_model(path=self.config.trained_model_path, model=self.model)

        Path(self.config.class_names_path).write_text(json.dumps(self.class_names, indent=2))
        history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
        Path(self.config.history_path).write_text(json.dumps(history_dict, indent=2))
        logger.info(f"Class names saved at: {self.config.class_names_path}")

    @staticmethod
    def save_model(path: Path, model: tf.keras.Model):
        model.save(path)
        logger.info(f"Trained model saved at: {path}")
