import os
from pathlib import Path

import hydra
from omegaconf import DictConfig

os.environ["AMINSFLOW_ROOT"] = str(Path(__file__).resolve().parent)


@hydra.main(version_base="1.3", config_path="configs", config_name="config.yaml")
def main(config: DictConfig):
    from src import utils
    from src.training_pipeline import train

    config = utils.extras(config)

    return train(config)


if __name__ == "__main__":
    main()
