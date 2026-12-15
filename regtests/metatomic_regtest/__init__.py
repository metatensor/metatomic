"""Reading the inputs and references of the regression tests"""

import json
import os
from collections import namedtuple
from typing import Dict

import metatensor_torch as mts
import torch
from metatensor_torch import Labels, TensorMap


Input = namedtuple(
    "Input",
    [
        "path",
        "directory",
        "model",
        "length_unit",
        "systems",
        "selected_atoms",
        "outputs",
    ],
)


def load_input(reference: str) -> Input:
    """
    Read the system, requested outputs, and expected values of the outputs for the given
    reference.
    """
    with open(reference) as fd:
        data = json.load(fd)

    selected_atoms = data.get("selected_atoms")
    if selected_atoms is not None:
        selected_atoms = Labels(
            ["system", "atom"], torch.tensor(selected_atoms, dtype=torch.int32)
        )

    return Input(
        path=reference,
        directory=os.path.dirname(reference),
        model=data["model"],
        length_unit=data["length_unit"],
        systems=data["systems"],
        selected_atoms=selected_atoms,
        outputs=data["outputs"],
    )


def load_expected(input: Input) -> Dict[str, TensorMap]:
    """Read the reference outputs stored next to the given input."""
    expected = {}
    for name, output in input.outputs.items():
        expected[name] = mts.load(os.path.join(input.directory, output["reference"]))

    return expected


__all__ = [
    "Input",
    "load_expected",
    "load_input",
]
