import os
import random
import shutil
import zipfile
import urllib.request as request
from pathlib import Path

from cnnClassifier import logger
from cnnClassifier.utils.common import get_size
from cnnClassifier.entity.config_entity import DataIngestionConfig


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def download_file(self):
        if not os.path.exists(self.config.local_data_file):
            filename, headers = request.urlretrieve(
                url=self.config.source_URL,
                filename=self.config.local_data_file,
            )
            logger.info(f"{filename} downloaded with the following info:\n{headers}")
        else:
            logger.info(
                f"File already exists of size: {get_size(Path(self.config.local_data_file))}"
            )

    def extract_zip_file(self):
        """Extracts the downloaded zip file into the data directory."""
        unzip_path = self.config.unzip_dir
        os.makedirs(unzip_path, exist_ok=True)
        with zipfile.ZipFile(self.config.local_data_file, "r") as zip_ref:
            zip_ref.extractall(unzip_path)
        logger.info(f"Extracted {self.config.local_data_file} to {unzip_path}")

    def split_train_test(self):
        """Copies the images into split/train/<class> and split/test/<class>.

        The test images are never seen during training or validation, so the
        evaluation stage reports performance on genuinely held-out data.
        The split is stratified (done per class) and reproducible (fixed seed).
        """
        source = Path(self.config.source_data_dir)
        if not source.exists():
            raise FileNotFoundError(f"Expected extracted images at {source}")

        split_dir = Path(self.config.split_dir)
        if split_dir.exists():
            shutil.rmtree(split_dir)

        rng = random.Random(self.config.params_seed)
        class_dirs = sorted(p for p in source.iterdir() if p.is_dir())
        if len(class_dirs) < 2:
            raise ValueError(f"Expected one sub-folder per class in {source}")

        for class_dir in class_dirs:
            images = sorted(
                p for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            rng.shuffle(images)
            n_test = max(1, round(len(images) * self.config.params_test_size))
            subsets = {"test": images[:n_test], "train": images[n_test:]}

            for subset, files in subsets.items():
                target = split_dir / subset / class_dir.name
                target.mkdir(parents=True, exist_ok=True)
                for f in files:
                    shutil.copy2(f, target / f.name)
                logger.info(f"{class_dir.name}: {len(files)} images -> {subset}")
