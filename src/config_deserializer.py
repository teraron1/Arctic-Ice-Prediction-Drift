from typing import Any, Dict, List

from generativelib.config_tools.base import ConfigReader
from generativelib.config_tools.default_values import MASK_PROCESSORS_KEY, MODELS_KEY
from generativelib.dataset.base import MaskProcessor
from generativelib.model.enums import ExecPhase


class TrainConfigDeserializer(ConfigReader):
    def __init__(self, config_folder_path: str, phase: ExecPhase):
        super().__init__(config_folder_path, phase)
        self._mask_processors: Dict[str, Any] = self.config.get(MASK_PROCESSORS_KEY, {})
        self._models: Dict[str, Any] = self.config.get(MODELS_KEY, {})

    def all_dataset_masks(self) -> List[MaskProcessor]:
        processors: List[MaskProcessor] = []

        for name, values in self._mask_processors.items():
            proc = MaskProcessor.from_dict(name, values)
            if proc:
                processors.append(proc)

        return processors