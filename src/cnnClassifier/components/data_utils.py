"""Shared image loading and preprocessing used by training, evaluation and prediction.

Keeping this in one place guarantees that every stage feeds the model images
prepared in exactly the same way.
"""
from pathlib import Path

import tensorflow as tf


AUTOTUNE = tf.data.AUTOTUNE


def preprocess(images):
    """VGG16 preprocessing: RGB -> BGR and ImageNet mean subtraction."""
    return tf.keras.applications.vgg16.preprocess_input(tf.cast(images, tf.float32))


def build_augmentation(seed: int = 42) -> tf.keras.Sequential:
    """Light augmentation suited to photos of droppings taken from above."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=seed),
            tf.keras.layers.RandomRotation(0.1, seed=seed),
            tf.keras.layers.RandomZoom(0.2, seed=seed),
        ],
        name="augmentation",
    )


def load_image_dataset(
    directory: Path,
    image_size,
    batch_size: int,
    *,
    seed: int = 42,
    shuffle: bool = True,
    subset: str = None,
    validation_split: float = None,
    class_names=None,
) -> tf.data.Dataset:
    """Loads images from directory/<class_name>/... with one-hot labels."""
    kwargs = dict(
        directory=str(directory),
        labels="inferred",
        label_mode="categorical",
        image_size=tuple(image_size[:2]),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
        class_names=list(class_names) if class_names else None,
    )
    if validation_split:
        kwargs.update(validation_split=validation_split, subset=subset)
    return tf.keras.utils.image_dataset_from_directory(**kwargs)


def prepare(dataset: tf.data.Dataset, augmentation=None) -> tf.data.Dataset:
    """Applies optional augmentation, then VGG16 preprocessing, then prefetching."""
    if augmentation is not None:
        dataset = dataset.map(
            lambda x, y: (augmentation(x, training=True), y),
            num_parallel_calls=AUTOTUNE,
        )
    dataset = dataset.map(lambda x, y: (preprocess(x), y), num_parallel_calls=AUTOTUNE)
    return dataset.prefetch(AUTOTUNE)
