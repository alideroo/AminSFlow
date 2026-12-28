from pathlib import Path
from typing import List
from src.tasks import on_prediction_mode

from torch import nn
import hydra
from omegaconf import DictConfig
from pytorch_lightning import LightningDataModule, LightningModule, Trainer, seed_everything
from pytorch_lightning.loggers import Logger

from src import utils

log = utils.get_logger(__name__)


def test(config: DictConfig) -> None:
    if config.get("seed"):
        seed_everything(config.seed, workers=True)

    checkpoint = Path(config.ckpt_path)
    if not checkpoint.is_absolute():
        project_path = Path(config.paths.root) / checkpoint
        checkpoint = project_path if project_path.is_file() else Path(config.paths.ckpt_dir) / checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    config.ckpt_path = str(checkpoint)

    datamodule, pl_module, logger, callbacks = utils.common_pipeline(config)

    trainer: Trainer = hydra.utils.instantiate(config.trainer, logger=logger, callbacks=callbacks)

    if trainer.logger:
        trainer.logger.log_hyperparams({"ckpt_path": config.ckpt_path})

    mode = config.mode

    data_split = config.get('data_split') or config.datamodule.get('test_split', 'test')
    datamodule.hparams.test_split = data_split

    with on_prediction_mode(pl_module, enable=mode == 'predict'):
        trainer.test(model=pl_module, datamodule=datamodule, ckpt_path=config.ckpt_path)
