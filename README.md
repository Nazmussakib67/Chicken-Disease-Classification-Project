# Chicken Disease Classification

An end-to-end image classification project that classifies photos of chicken droppings as **Coccidiosis** or **Healthy**, using transfer learning from VGG16. The project is organized as a modular, configuration-driven ML pipeline, reproducible with DVC and served through a small Flask web app.

> Research and learning project. Not a veterinary diagnostic tool.

## Pipeline

| Stage | Script | What it does |
|---|---|---|
| 1. Data ingestion | `stage_01_data_ingestion.py` | Downloads and unzips the dataset, then makes a stratified, seeded **train/test split** (20% of images held out and never used in training) |
| 2. Prepare base model | `stage_02_prepare_base_model.py` | Loads VGG16 pretrained on ImageNet, freezes the convolutional base and adds a 2-class softmax head |
| 3. Training | `stage_03_training.py` | Trains on the training images with augmentation (flips, rotation, zoom), using 20% of them for validation |
| 4. Evaluation | `stage_04_evaluation.py` | Evaluates on the held-out test images: accuracy, per-class precision/recall/F1, ROC-AUC, confusion matrix → `scores.json` |

All paths live in `config/config.yaml` and all hyperparameters in `params.yaml`.

## Project structure

```
config/config.yaml         paths for every stage
params.yaml                hyperparameters
dvc.yaml                   DVC pipeline (4 stages)
main.py                    runs all stages in order
app.py                     Flask app: web page, /predict, /train
template/index.html        upload page
src/cnnClassifier/
    components/            data_ingestion, prepare_base_model, training, evaluation, data_utils
    config/configuration.py
    entity/config_entity.py
    pipeline/              stage_01 … stage_04, predict.py
    utils/common.py
research/                  exploration notebooks
```

## How to run

**Easiest: Google Colab.** Open `research/run_on_colab.ipynb` in Colab and run the cells in order.

**Locally:**

```bash
# 1. Create an environment (Python 3.10–3.12) and install
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Run the whole pipeline
python main.py
#    or, with DVC (re-runs only the stages whose inputs changed):
dvc init      # first time only
dvc repro

# 3. See the results
cat scores.json
#    confusion matrix: artifacts/evaluation/confusion_matrix.png

# 4. Start the web app and open http://localhost:8080
python app.py
```

Training runs on a CPU in a reasonable time because the dataset is small and the VGG16 base is frozen. A GPU (for example Google Colab) makes it faster.

## Results

_Fill in after running the pipeline (from `scores.json`)._

| Metric (held-out test set) | Value |
|---|---|
| Accuracy | – |
| Macro F1 | – |
| ROC-AUC | – |

## Limitations

- The dataset is small, so test metrics have wide uncertainty; a single split can be optimistic or pessimistic.
- Images come from one public source; performance on photos taken elsewhere (other farms, cameras, lighting) is unknown.
- Only two classes are covered; other poultry diseases are not.

## Dataset

Chicken fecal images (Coccidiosis vs. Healthy), downloaded automatically by the ingestion stage from the URL in `config/config.yaml`.
