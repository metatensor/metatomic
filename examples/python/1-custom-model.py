"""
.. _python-tutorial-custom-model:

Defining a custom model
=======================

This tutorial shows how to define a new metatomic model in Python, first with
:py:class:`metatomic.NumpyModel`, then with :py:class:`metatomic.TorchModel`. Both
models compute the Lennard-Jones energy of argon, which the :ref:`engine tutorial
<python-tutorial-engine>` also uses.
"""

import ase.build
import numpy as np
import torch
import vesin
from metatensor import Labels, TensorBlock, TensorMap

import metatomic


# %%
#
# The Lennard-Jones potential
# ---------------------------
#
# The energy is a sum over all pairs of atoms closer than the cutoff, shifted to be
# zero at the cutoff. We use lengths in Angstrom and energies in kJ/mol. Both models
# need the same half pair list, containing each pair once.

SIGMA = 3.405
EPSILON = 0.997
CUTOFF = 7.0

PAIRS = metatomic.PairListOptions(cutoff=CUTOFF, full_list=False, strict=True)


def lennard_jones(distances):
    return 4 * EPSILON * ((SIGMA / distances) ** 12 - (SIGMA / distances) ** 6)


SHIFT = lennard_jones(CUTOFF)

# %%
#
# A NumPy model
# -------------
#
# The capabilities tell the engine which atomic types, units and outputs the model
# supports. NumPy can not compute derivatives, so our energy declares its gradient
# with respect to the positions and ``execute_inner`` computes it by hand from the
# pair vectors. The energy has one row per system, and its gradient one row per
# atom.
#
# :py:class:`metatomic.testing.LennardJonesModel` is a complete version of this
# model, which also computes the stress and supports ``selected_atoms``.


class NumpyLennardJones(metatomic.NumpyModel):
    def capabilities(self):
        energy = metatomic.Quantity(
            name="energy",
            unit="kJ/mol",
            sample_kind="system",
            gradients=["positions"],
        )

        return metatomic.ModelCapabilities(
            atomic_types=[18],
            interaction_range=CUTOFF,
            length_unit="angstrom",
            supported_devices=["cpu"],
            dtype="float64",
            outputs=[energy],
        )

    def metadata(self):
        return metatomic.ModelMetadata(name="Lennard-Jones argon (NumPy)")

    def requested_pair_lists(self, requested_outputs):
        return [PAIRS]

    def execute_inner(self, systems, selected_atoms, requested_outputs):
        if selected_atoms is not None:
            raise ValueError("selected_atoms is not supported")

        energies = []
        gradients = []

        for system in systems:
            pairs = system.pairs(PAIRS)
            first_atom = pairs.samples.column("first_atom")
            second_atom = pairs.samples.column("second_atom")

            vectors = pairs.values.reshape(-1, 3)
            distances = np.linalg.norm(vectors, axis=1)

            energies.append(np.sum(lennard_jones(distances) - SHIFT))

            # derivative of the pair energy with respect to the distance
            repulsion = 12 * SIGMA**12 / distances**13
            attraction = 6 * SIGMA**6 / distances**7
            derivatives = 4 * EPSILON * (attraction - repulsion)

            # and with respect to the pair vector
            pair_gradients = (derivatives / distances)[:, None] * vectors

            gradient = np.zeros((len(system), 3))
            np.add.at(gradient, second_atom, pair_gradients)
            np.add.at(gradient, first_atom, -pair_gradients)
            gradients.append(gradient)

        block = TensorBlock(
            values=np.array(energies).reshape(-1, 1),
            samples=Labels.range("system", len(systems)),
            components=[],
            properties=Labels.range("energy", 1),
        )

        if "positions" in requested_outputs[0].gradients:
            samples = [
                [system_i, system_i, atom_i]
                for system_i, system in enumerate(systems)
                for atom_i in range(len(system))
            ]

            block.add_gradient(
                "positions",
                TensorBlock(
                    values=np.concatenate(gradients).reshape(-1, 3, 1),
                    samples=Labels(
                        ["sample", "system", "atom"],
                        np.array(samples, dtype=np.int32),
                    ),
                    components=[Labels.range("xyz", 3)],
                    properties=Labels.range("energy", 1),
                ),
            )

        return [TensorMap(Labels.range("_", 1), [block])]


# %%
#
# A PyTorch model
# ---------------
#
# A :py:class:`metatomic.TorchModel` computes its outputs in ``forward``, where the
# data of the systems are torch tensors. The outputs must also contain torch
# tensors, including in the :py:class:`metatensor.Labels`.
#
# The capabilities only declare the energy. :py:class:`metatomic.TorchModel` adds
# the gradients with respect to the positions and the strain, and computes them
# with autograd, as long as the energy is computed from the positions, the cell or
# the pair vectors.


class TorchLennardJones(metatomic.TorchModel):
    def capabilities(self):
        energy = metatomic.Quantity(name="energy", unit="kJ/mol", sample_kind="system")

        return metatomic.ModelCapabilities(
            atomic_types=[18],
            interaction_range=CUTOFF,
            length_unit="angstrom",
            supported_devices=["cpu"],
            dtype="float64",
            outputs=[energy],
        )

    def metadata(self):
        return metatomic.ModelMetadata(name="Lennard-Jones argon (PyTorch)")

    def requested_pair_lists(self, requested_outputs):
        return [PAIRS]

    def forward(self, systems, selected_atoms, outputs):
        if selected_atoms is not None:
            raise ValueError("selected_atoms is not supported")

        energies = []
        for system in systems:
            vectors = system.pairs(PAIRS).values.reshape(-1, 3)
            distances = torch.linalg.norm(vectors, dim=1)

            energies.append(torch.sum(lennard_jones(distances) - SHIFT))

        device = systems[0].positions.device
        system_indices = torch.arange(len(systems), dtype=torch.int32, device=device)

        block = TensorBlock(
            values=torch.stack(energies).reshape(-1, 1),
            samples=Labels("system", system_indices.reshape(-1, 1)),
            components=[],
            properties=Labels(
                "energy",
                torch.zeros((1, 1), dtype=torch.int32, device=device),
            ),
        )

        keys = Labels("_", torch.zeros((1, 1), dtype=torch.int32, device=device))

        return [TensorMap(keys, [block])]


# %%
#
# Running the models
# ------------------
#
# We run both models the same way an engine would, on a box of argon with randomly
# displaced atoms. The pair list is computed with `vesin`_.
#
# .. _vesin: https://luthaf.fr/vesin/

atoms = ase.build.bulk("Ar", "fcc", a=5.26, cubic=True) * 3
atoms.rattle(stdev=0.1, seed=0)


def compute_pairs(atoms):
    neighbor_list = vesin.NeighborList(cutoff=PAIRS.cutoff, full_list=PAIRS.full_list)

    i, j, shifts, vectors = neighbor_list.compute(
        points=atoms.positions,
        box=atoms.cell.array,
        periodic=True,
        quantities="ijSD",
    )

    samples = Labels(
        ["first_atom", "second_atom", "cell_shift_a", "cell_shift_b", "cell_shift_c"],
        np.column_stack([i, j, shifts]).astype(np.int32),
    )

    return TensorBlock(
        values=vectors.reshape(-1, 3, 1),
        samples=samples,
        components=[Labels.range("xyz", 3)],
        properties=Labels.range("distance", 1),
    )


def run(model):
    system = metatomic.System(
        types=atoms.numbers.astype(np.int32),
        positions=atoms.positions,
        cell=atoms.cell.array,
        pbc=atoms.pbc,
        length_unit="angstrom",
    )
    system.add_pairs(PAIRS, compute_pairs(atoms))

    energy = metatomic.Quantity(
        name="energy",
        unit="kJ/mol",
        sample_kind="system",
        gradients=["positions"],
    )

    outputs = metatomic.execute_model(
        model,
        [system],
        [energy],
        check_consistency=True,
    )

    # the outputs of the PyTorch model contain torch tensors
    return outputs[0].to(array_backend="numpy").block()


numpy_energy = run(NumpyLennardJones())
torch_energy = run(TorchLennardJones())

print("energy:", numpy_energy.values[0, 0], "kJ/mol")

# %%
#
# The gradients computed by hand in the NumPy model match the ones from autograd.

assert np.allclose(numpy_energy.values, torch_energy.values)
assert np.allclose(
    numpy_energy.gradient("positions").values,
    torch_energy.gradient("positions").values,
)

# %%
#
# Using the models in engines
# ---------------------------
#
# Python engines use these models directly, as we did above. Engines in other
# languages load them with the Python plugin, from a script that defines the model
# class and creates a ``model`` variable, such as ``model = NumpyLennardJones()``:
#
# .. code-block:: python
#
#     metatomic.load_plugin(metatomic.utils.python_plugin_path)
#     model = metatomic.load_model("lennard_jones.py", plugin_name="python")
