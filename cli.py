import argparse
import torch

from generativelib.model.arch.enums import ModelTypes
from generativelib.model.enums import ExecPhase

from src.config_deserializer import TrainConfigDeserializer

configs_folder = './configs'


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str)
    parser.add_argument('--load_weights', action='store_true')
    parser.add_argument('--gui', action='store_true', help='Launch GUI interface')
    return parser.parse_args()

def main():
    args = parse_arguments()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.gui:
        print("GUI ещё не сделан.")
        pass
    else:
        # model_type = ModelTypes[args.model.upper()]
        t_conf_deserializer = TrainConfigDeserializer(configs_folder, ExecPhase.TRAIN)

        # if train_context:
        #     train_manager = train_context.get_train_manager(device)
        #     train_manager.run(is_load_weights=args.load_weights)

if __name__ == '__main__':
    main()