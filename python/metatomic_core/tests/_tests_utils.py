import os

import torch


def can_use_mps_backend():
    return (
        # Github Actions M1 runners don't have a GPU accessible
        os.environ.get("GITHUB_ACTIONS") is None
        and torch.backends.mps.is_built()
        and torch.backends.mps.is_available()
        # torch < 2.9 fails with "Cannot pack tensors on mps"
        # when exporting MPS tensors to DLPack
        and torch.__version__ >= (2, 9)
    )
