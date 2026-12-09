from cnnClassifier import logger
from cnnClassifier.pipeline.stage_01_data_ingestion import DataIngestionTrainingPipeline
from cnnClassifier.pipeline.stage_02_prepare_base_model import PrepareBaseModelTrainingPipeline
from cnnClassifier.pipeline.stage_03_training import ModelTrainingPipeline
from cnnClassifier.pipeline.stage_04_evaluation import EvaluationPipeline


STAGES = [
    ("Data Ingestion stage", DataIngestionTrainingPipeline),
    ("Prepare base model", PrepareBaseModelTrainingPipeline),
    ("Training", ModelTrainingPipeline),
    ("Evaluation stage", EvaluationPipeline),
]


for STAGE_NAME, Pipeline in STAGES:
    try:
        logger.info(f"*******************")
        logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")
        Pipeline().main()
        logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
