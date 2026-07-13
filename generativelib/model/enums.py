from enum import Enum, auto


class ExecPhase(Enum):
    '''Режимы работы'''
    TRAIN = auto()
    VALID = auto()
    TEST = auto()
    INFER = auto()
    ANY = auto()