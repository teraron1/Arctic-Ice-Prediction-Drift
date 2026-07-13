import os
from typing import Any, Dict

from generativelib.common.utils import Utils
from generativelib.config_tools.default_values import get_default_conf
from generativelib.model.enums import ExecPhase


class ConfigReader:
    def __init__(self, config_folder: str, phase: ExecPhase):
        self.phase = phase

        os.makedirs(config_folder, exist_ok=True)

        self.conf_path = os.path.join(config_folder, f'{self.phase.name}_config.json')

        self.config: Dict[str, Any] = {}
        self.__init_config()

        self.global_params: Dict[str, Any] = self.config.get('global_params', {})

        if not self.global_params:
            print(f'global params отсутствует в {self.conf_path}')

    def __create_config(self):
        print(f'Создаем файл конфигурации по умолчанию для {self.phase}')
        default_config = get_default_conf(self.phase)
        Utils.to_json(default_config, self.conf_path)

    def __init_config(self):
        if not os.path.exists(self.conf_path):
            self.__create_config()

        self.config = Utils.from_json(self.conf_path)