import torch
import torchvision.transforms.v2

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Type, cast

from generativelib.dataset.loader import DatasetCreator
from generativelib.model.arch.enums import Modules, ModelTypes
from generativelib.model.enums import ExecPhase
from generativelib.model.evaluators.base import LossItem
from generativelib.model.train.base import OptimizationTemplate
from generativelib.model.train.train import CheckpointHook, VisualizeHook

from src.config_deserializer import TrainConfigDeserializer


@dataclass
class InitLossData:
    callable_type: Type[nn.Module]
    name: str
    weight: float
    exec_phase: ExecPhase
    init: Dict[str, Any]


class TrainContext(ABC):
    def __init__(
        self, 
        config_serializer: TrainConfigDeserializer,
        model_type: ModelTypes,
        model_template_type: Type[OptimizationTemplate]
    ) -> None:
        self.config_serializer = config_serializer
        self.model_type = model_type
        self.model_template_type = model_template_type
    
    MODULE_LOSSES: Dict[Modules, List[InitLossData]] = {}
    TARGET_LOSS_MODULE: Optional[Modules] = None

    def _add_model_evaluators(self, template: OptimizationTemplate) -> None:
        """Добавляет лоссы"""
        optimizers_collection = template.optimizers
        target_optimizer = None
        target_module = None
        
        if self.TARGET_LOSS_MODULE:
            target_optimizer = optimizers_collection.by_type(self.TARGET_LOSS_MODULE) if self.TARGET_LOSS_MODULE else None
        
        if target_optimizer:
            target_module = target_optimizer.module
        
        for mod_type, losses in self.MODULE_LOSSES.items():
            mod_losses = []
            
            for loss in losses:
                callable_fn = loss.callable_type(target_module, **loss.init) if target_module else loss.callable_type(**loss.init)
                
                loss_it = LossItem(
                    loss_callable=callable_fn,
                    name=loss.name,
                    weight=loss.weight,
                    exec_phase=loss.exec_phase
                )
                
                mod_losses.append(loss_it)
                
            optimizers_collection.add_losses({
                mod_type: mod_losses
            })

    def _model_template(self) -> OptimizationTemplate:
        model_params = self.config_serializer.model_params(self.model_type)
        arch_collection = self.config_serializer.optimize_collection(self.model_type)
        template = self.model_template_type(model_params, arch_collection)
        return template
    
    def _dataset_creator(self, dataset_metadata: Dict[str, Any], transforms: torchvision.transforms.v2.Compose) -> DatasetCreator:
        mask_processors = self.config_serializer.all_dataset_masks()
        dataset_params = self.config_serializer.get_global_section("dataset")

        return DatasetCreator(
            metadata=dataset_metadata,
            mask_processors=mask_processors,
            transforms=transforms,
            dataset_params=dataset_params
        )
    
    def _visualize_hook(
            self,
            gen_callable: Callable
    ) -> VisualizeHook:
        glob_train_params = self.config_serializer.get_global_section(ExecPhase.TRAIN.name.lower())
        visualize_interval = glob_train_params.get('visualize_interval', 5)

        return VisualizeHook(
            generate_fn=gen_callable,
            interval=visualize_interval
        )
    
    def _checkpoint_hook(self) -> CheckpointHook:
        glob_train_params = self.config_serializer.get_global_section(ExecPhase.TRAIN.name.lower())
        checkpoint_interval = glob_train_params.get('checkpoint_interval', 5)
        return CheckpointHook(checkpoint_interval)