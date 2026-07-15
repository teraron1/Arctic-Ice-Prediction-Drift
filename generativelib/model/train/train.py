from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Dict

import os
import torch
import matplotlib

from matplotlib import pyplot as plt
matplotlib.use('Agg')

from generativelib.model.common.checkpoint import CheckpointManager
from generativelib.model.common.interfaces import ITorchState
from generativelib.model.enums import ExecPhase


@dataclass
class TrainData:
    epochs: int
    model_out_folder: str
    visualize_hook: VisualizeHook
    checkpoint_hook: CheckpointHook


class VisualizeHook:
    def __init__(self, generate_fn: Callable, interval: int):
        self.interval = interval
        self.generate_fn = generate_fn

    def __save(
        self,
        folder_path: str,
        inp: torch.Tensor,
        trg: torch.Tensor,
        gen: torch.Tensor,
        phase: ExecPhase,
        samples: int = 3
    ) -> None:
        cols = min(samples, inp.size(0), 5)
        plt.figure(figsize=(12, 12), dpi=300)

        for row_idx, batch in enumerate((inp, gen, trg)):
            for col_idx in range(cols):
                img = batch[col_idx].detach().cpu().squeeze().numpy()
                ax = plt.subplot(3, cols, row_idx * cols + col_idx + 1)
                ax.imshow(img, cmap='gray', vmin=0, vmax=1)
                ax.set_title(f"{['Input', 'Gen', 'Target'][row_idx]} {col_idx+1}")
                ax.axis('off')
        plt.suptitle(f"Phase: {phase.name}", y=1.02)
        plt.tight_layout(pad=3)

        os.makedirs(folder_path, exist_ok=True)
        path = os.path.join(folder_path, f"{phase.name}.png")

        plt.savefig(path)
        plt.close()

    def __call__(self, device, folder_path: str, epoch_id, phase, loader):
        if (epoch_id + 1) % self.interval == 0:
            with torch.no_grad():
                inp, trg, mask = next(iter(loader))
                proc_inp, gen = self.generate_fn(inp.to(device), mask.to(device))
                self.__save(folder_path, proc_inp, trg, gen, phase)


class CheckpointHook:
    def __init__(self, interval: int):
        self.interval = interval

    def __call__(self, folder_path: str, epoch_id: int, obj: ITorchState):
        file_path = os.path.join(folder_path, 'checkpoint.pt')

        if (epoch_id + 1) % self.interval == 0:
            CheckpointManager.save_state(obj, file_path)