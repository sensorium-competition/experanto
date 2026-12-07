import numpy as np
import torch
from omegaconf import OmegaConf

from experanto.datasets import ChunkDataset


def _transforms_for(modality_config):
    # Build only the transforms, without loading an experiment from disk.
    dataset = ChunkDataset.__new__(ChunkDataset)
    dataset.device_names = ("screen",)
    dataset.modality_config = modality_config
    return dataset.initialize_transforms()["screen"]


def test_screen_transforms_from_dictconfig_are_applied():
    # Configs loaded with OmegaConf hold DictConfig entries, not dicts.
    modality_config = OmegaConf.create(
        {
            "screen": {
                "transforms": {
                    "crop": {
                        "_target_": "torchvision.transforms.v2.CenterCrop",
                        "size": 4,
                    }
                }
            }
        }
    )
    frames = np.zeros((3, 8, 10), dtype=np.float32)

    out = _transforms_for(modality_config)(frames)

    assert isinstance(out, torch.Tensor)
    assert out.shape == (3, 1, 4, 4)
