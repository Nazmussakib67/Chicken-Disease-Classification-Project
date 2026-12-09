import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from cnnClassifier.components.data_utils import preprocess


MODEL_PATH = Path("artifacts/training/model.keras")
CLASS_NAMES_PATH = Path("artifacts/training/class_names.json")
IMAGE_SIZE = (224, 224)

_model = None


def _get_model():
    """Loads the trained model once and reuses it for later predictions."""
    global _model
    if _model is None:
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model


class PredictionPipeline:
    def __init__(self, filename):
        self.filename = filename

    def predict(self):
        model = _get_model()
        class_names = json.loads(CLASS_NAMES_PATH.read_text())

        image = tf.keras.utils.load_img(self.filename, target_size=IMAGE_SIZE)
        batch = np.expand_dims(tf.keras.utils.img_to_array(image), axis=0)
        probs = model.predict(preprocess(batch), verbose=0)[0]

        best = int(np.argmax(probs))
        return [
            {
                "image": class_names[best],
                "confidence": round(float(probs[best]), 4),
                "probabilities": {
                    name: round(float(p), 4) for name, p in zip(class_names, probs)
                },
            }
        ]
