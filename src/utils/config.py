import importlib
from pathlib import Path
from typing import Any
import logging
from pytorch_lightning.utilities import rank_zero_only
import hydra
from omegaconf import DictConfig, OmegaConf

def get_logger(name=__name__) -> logging.Logger:
    logger = logging.getLogger(name)

    for level in (
        "debug",
        "info",
        "warning",
        "error",
        "exception",
        "fatal",
        "critical",
    ):
        setattr(logger, level, rank_zero_only(getattr(logger, level)))

    return logger


log = get_logger(__name__)


def make_config(**kwargs):
    return OmegaConf.structured(kwargs)


def compose_config(**kwds):
    return OmegaConf.create(kwds)


def merge_config(default_cfg, override_cfg):
    return OmegaConf.merge(default_cfg, override_cfg)


def load_yaml_config(fpath: str) -> OmegaConf:
    return OmegaConf.load(fpath)


def resolve_experiment_config(config: DictConfig):
    from omegaconf import open_dict

    with open_dict(config):
        config.pop("callbacks", None)
        if config.experiment_path is None:
            return config

        experiment = Path(config.paths.root) / config.experiment_path
        saved = OmegaConf.load(experiment / ".hydra/config.yaml")
        config.experiment_path = str(experiment)
        config.paths.log_dir = str(experiment)
        config.paths.ckpt_dir = str(experiment / "checkpoints")
        for key in ("datamodule", "model", "task", "train", "name"):
            config[key] = saved[key]

        if config.task._target_ == "fixedbb/mb_pifold":
            config.task._target_ = "fixedbb/aminsflow_pifold"
            generator = config.task.generator
            generator.flow_steps = generator.pop("diffusion_steps", 25)
            generator.flow_schedule = generator.pop("diffusion_noise_schedule", "interpolation")
            if generator.strategy == "discrete_diffusion":
                generator.strategy = "discrete_flow"

        overrides = hydra.core.hydra_config.HydraConfig.get().overrides.task
        for override in overrides:
            key = override.partition("=")[0]
            if key.startswith(("datamodule.", "task.", "model.", "train.")):
                OmegaConf.update(config, key, OmegaConf.select(OmegaConf.from_dotlist([override]), key))
        if str(config.datamodule.data_dir).startswith("../data/"):
            config.datamodule.data_dir = str(config.datamodule.data_dir).removeprefix("../")
    return config


def _convert_target_to_string(t: Any) -> Any:
    if callable(t):
        return f"{t.__module__}.{t.__qualname__}"
    else:
        return t


def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)


def instantiate_from_config(cfg: OmegaConf, group=None, **override_kwargs):
    if "_target_" not in cfg:
        raise KeyError("Expected key `_target_` to instantiate.")

    if group is None:
        return hydra.utils.instantiate(cfg, **override_kwargs)
    else:
        from . import registry
        _target_ = cfg.pop('_target_')
        target = registry.get_module(group_name=group, module_name=_target_)
        if target is None:
            raise KeyError(
                f'{_target_} is not a registered <{group}> class [{registry.get_registered_modules(group)}].')
        target = _convert_target_to_string(target)
        log.info(f"    Resolving {group} <{_target_}> -> <{target}>")

        target_cls = get_obj_from_str(target)
        try:
            return target_cls(**cfg, **override_kwargs)
        except:
            cfg = merge_config(cfg, override_kwargs)
            return target_cls(cfg)