from __future__ import annotations
import torch

from dataclasses import dataclass
from torch import nn
from typing import Callable, Dict, List, Optional, Self

from generativelib.model.enums import ExecPhase
from generativelib.model.evaluators.enums import EvaluatorType, LossName, MetricName
from generativelib.model.evaluators.losses import *

from sklearn.metrics import f1_score, jaccard_score, precision_score


LOSSES = {
    LossName.BCE_Logits.name: nn.BCEWithLogitsLoss,
    LossName.BCE.name: nn.BCELoss,
    LossName.L1.name: nn.L1Loss,
    LossName.EDGE.name: EdgeLoss,
    LossName.FOCAL.name: FocalLoss,
    LossName.DICE.name: DiceLoss
}

METRICS = {
    MetricName.PRECISION.name: precision_score,
    MetricName.F1.name: f1_score,
    MetricName.IOU.name: jaccard_score,
}

@dataclass
class LossItem:
    """Датакласс для метрики или лосса и нужной логикой """
    loss_callable: torch.nn.Module
    name: str
    weight: float = 1.0
    exec_phase: ExecPhase = ExecPhase.ANY
    
    @classmethod
    def from_dict(cls, eval_name: str, eval_info: Dict) -> Optional[Self]:
        from generativelib.config_tools.default_values import EXEC_PHASE_KEY, EXECUTION_KEY, INIT_KEY
        exec_params = eval_info[EXECUTION_KEY]
        init_params = eval_info[INIT_KEY]
        
        weight = exec_params["weight"]
        if weight > 0.0:
            loss_cls = LOSSES[eval_name] # класс лосса
            loss_callable = loss_cls(**init_params) # nn.Module как callable_fn для LossItem
            phase = ExecPhase[exec_params[EXEC_PHASE_KEY]]
            
            # LossItem
            return cls(
                loss_callable=loss_callable,
                name=eval_name,
                weight=weight,
                exec_phase=phase
            )
        
        return None

    def __call__(self, generated_sample: 'torch.Tensor', real_sample: 'torch.Tensor') -> 'torch.Tensor':
        return self.loss_callable(generated_sample, real_sample) * self.weight

    def to(self, device: torch.device):
        self.loss_callable.to(device)