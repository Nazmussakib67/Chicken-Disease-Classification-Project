import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from cnnClassifier import logger
from cnnClassifier.entity.config_entity import EvaluationConfig
from cnnClassifier.components.data_utils import load_image_dataset, prepare


class Evaluation:
    """Evaluates the trained model on the held-out test images."""

    def __init__(self, config: EvaluationConfig):
        self.config = config

    def load(self):
        self.model = tf.keras.models.load_model(self.config.path_of_model)
        self.class_names = json.loads(Path(self.config.class_names_path).read_text())
        # Pass class_names so label indices match the order used in training.
        test_ds = load_image_dataset(
            directory=self.config.test_data,
            image_size=self.config.params_image_size,
            batch_size=self.config.params_batch_size,
            shuffle=False,
            class_names=self.class_names,
        )
        self.test_ds = prepare(test_ds)

    def evaluation(self):
        loss, accuracy = self.model.evaluate(self.test_ds, verbose=0)

        y_true = np.concatenate([np.argmax(y, axis=1) for _, y in self.test_ds])
        y_prob = self.model.predict(self.test_ds, verbose=0)
        y_pred = np.argmax(y_prob, axis=1)

        report = classification_report(
            y_true,
            y_pred,
            labels=list(range(len(self.class_names))),
            target_names=self.class_names,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(self.class_names))))

        self.scores = {
            "n_test_images": int(len(y_true)),
            "loss": float(loss),
            "accuracy": float(accuracy),
            "per_class": {
                name: {
                    "precision": float(report[name]["precision"]),
                    "recall": float(report[name]["recall"]),
                    "f1": float(report[name]["f1-score"]),
                    "support": int(report[name]["support"]),
                }
                for name in self.class_names
            },
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "confusion_matrix": {"labels": self.class_names, "matrix": cm.tolist()},
        }
        if len(self.class_names) == 2 and len(set(y_true)) == 2:
            self.scores["roc_auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))

        self._plot_confusion_matrix(cm)
        logger.info(json.dumps(self.scores, indent=2))

    def _plot_confusion_matrix(self, cm):
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(self.class_names)), self.class_names)
        ax.set_yticks(range(len(self.class_names)), self.class_names)
        ax.set(xlabel="Predicted", ylabel="Actual", title="Held-out test set")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
        fig.tight_layout()
        fig.savefig(self.config.confusion_matrix_path)
        plt.close(fig)

    def save_score(self):
        Path(self.config.scores_path).write_text(json.dumps(self.scores, indent=4))
        logger.info(f"Scores saved at: {self.config.scores_path}")
