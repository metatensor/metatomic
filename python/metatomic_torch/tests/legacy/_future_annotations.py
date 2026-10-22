# This model lives in its own file because `from __future__ import annotations` applies
# to the whole module, and would turn all annotations in `model.py` into strings.
from __future__ import annotations

from typing import Optional

import torch
from metatensor_torch import Labels, TensorMap

from metatomic_torch import ModelOutput, System


class FutureAnnotationsModel(torch.nn.Module):
    def forward(
        self,
        systems: list[System],
        outputs: dict[str, ModelOutput],
        selected_atoms: Optional[Labels],
    ) -> dict[str, TensorMap]:
        return {}
