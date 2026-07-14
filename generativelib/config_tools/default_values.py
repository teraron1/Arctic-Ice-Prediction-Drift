from generativelib.model.evaluators.base import LOSSES

from generativelib.model.arch.enums import Modules, ModelTypes
from generativelib.model.enums import ExecPhase


# Константы для ключей
ARCH_PARAMS_KEY = "arch"
DATASET_KEY = "dataset"
EXEC_PHASE_KEY = "exec_phase"
EXECUTION_KEY = "execution"
GLOBAL_PARAMS_KEY = "global_params"
INIT_KEY = "init"
LOSSES_KEY = "losses"
MASK_PROCESSORS_KEY = "mask_processors"
MODELS_KEY = "models"
MODEL_PARAMS_KEY = "model_params"
MODULES_KEY = "modules"
OPTIMIZER_KEY = "optimizer"
PATH_KEYS = "path"


def get_default_train_conf():
    global_params = {
        ExecPhase.TRAIN.name.lower(): {
            "epochs": 1000,
            "visualize_interval": 5,
            "checkpoint_interval": 5,
        },
        DATASET_KEY: {
            "img_size": 256,
            "batch_size": 8,
            "augs": 100,
            "validation_size": 0.2,
            "shuffle": False,
            "workers": 4,
        },
        PATH_KEYS: {
            "dataset": ".data/preprocessed",
            "processed": ".data/processed",
        }
    }
    mask_processors = {
        "Padding": {
            "enabled": False,
            "params": {
                "ratio": 0.15,
            }
        },
        "EllipsoidPadding": {
            "enabled": False,
            "params": {
                "ratio": 0.15,
            }
        },
        "RandomWindow": {
            "enabled": False,
            "params": {
                "window_scale_size": 0.8,
            }
        },
        "RandomHoles": {
            "enabled": False,
            "params": {
                "count": 2,
                "min_sz": 40,
                "max_sz": 50,
            }
        }
    }
    models = {}

    losses = {
        loss_name: {
            EXECUTION_KEY: {
                "weight": 0.0,
                EXEC_PHASE_KEY: ExecPhase.TRAIN.name
            },
            INIT_KEY: {}
        }
        for loss_name in LOSSES
    }

    for module in Modules:
        pass

    return {
        GLOBAL_PARAMS_KEY: global_params,
        MASK_PROCESSORS_KEY: mask_processors,
        MODELS_KEY: models
    }

def get_default_conf(phase: ExecPhase):
    if phase == ExecPhase.TRAIN:
        return get_default_train_conf()