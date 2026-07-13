from generativelib.config_tools.base import ConfigReader
from generativelib.model.enums import ExecPhase


class TrainConfigDeserializer(ConfigReader):
    def __init__(self, config_folder_path: str, phase: ExecPhase):
        super().__init__(config_folder_path, phase)