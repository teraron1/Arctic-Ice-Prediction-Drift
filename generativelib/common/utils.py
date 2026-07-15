import cv2
import json
import numpy as np
import os
import random
import torch


#Вспомогательные функции (работа с изображениями, JSON и воспроизводимость)
class Utils:
    '''Вспомогательные функции'''

    @staticmethod
    def cv2_load_image(filename: str, cv2_read_mode: int=-1):
        if cv2_read_mode == -1:
            img = cv2.imread(filename)
        else:
            img = cv2.imread(filename, cv2_read_mode)

        if img is None:
            raise ValueError(f"Failed to load image {filename}")
        
        return img

    @staticmethod
    def from_json(path):
        with open(path, 'r', encoding='utf8') as f:
            return json.load(f)
        
    @staticmethod
    def seed_everything(seed):
        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        np.random.seed(seed)
        if seed is None:
            torch.manual_seed(torch.initial_seed())
            torch.cuda.manual_seed(torch.initial_seed())
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = False
        else:
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = True

    @staticmethod
    def to_json(data, path):
        with open(path, 'w', encoding='utf8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)