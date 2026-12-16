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
# zero at the cutoff. We use lengths in Angstrom and energies in kJ/mol, with the
# parameters of argon. Both models take ``sigma``, ``epsilon`` and the cutoff as
# parameters, and need a half pair list, containing each pair once.

SIGMA = 3.405
EPSILON = 0.997
CUTOFF = 7.0


def lennard_jones(distances, sigma, epsilon):
    return 4 * epsilon * ((sigma / distances) ** 12 - (sigma / distances) ** 6)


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
    def __init__(self, sigma, epsilon, cutoff):
        super().__init__()

        self._sigma = sigma
        self._epsilon = epsilon
        self._cutoff = cutoff
        self._shift = lennard_jones(cutoff, sigma, epsilon)

        self._pairs = metatomic.PairListOptions(
            cutoff=cutoff,
            full_list=False,
            strict=True,
        )

    def capabilities(self):
        energy = metatomic.Quantity(
            name="energy",
            unit="kJ/mol",
            sample_kind="system",
            gradients=["positions"],
        )

        return metatomic.ModelCapabilities(
            atomic_types=[18],
            interaction_range=self._cutoff,
            length_unit="angstrom",
            supported_devices=["cpu"],
            dtype="float64",
            outputs=[energy],
        )

    def metadata(self):
        return metatomic.ModelMetadata(name="Lennard-Jones argon (NumPy)")

    def requested_pair_lists(self, requested_outputs):
        return [self._pairs]

    def execute_inner(self, systems, selected_atoms, requested_outputs):
        if selected_atoms is not None:
            raise ValueError("selected_atoms is not supported")

        energies = []
        gradients = []

        for system in systems:
            pairs = system.pairs(self._pairs)
            first_atom = pairs.samples.column("first_atom")
            second_atom = pairs.samples.column("second_atom")

            vectors = pairs.values.reshape(-1, 3)
            distances = np.linalg.norm(vectors, axis=1)

            pair_energies = lennard_jones(distances, self._sigma, self._epsilon)
            energies.append(np.sum(pair_energies - self._shift))

            # derivative of the pair energy with respect to the distance
            repulsion = 12 * self._sigma**12 / distances**13
            attraction = 6 * self._sigma**6 / distances**7
            derivatives = 4 * self._epsilon * (attraction - repulsion)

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
    def __init__(self, sigma, epsilon, cutoff):
        super().__init__()

        self._sigma = sigma
        self._epsilon = epsilon
        self._cutoff = cutoff
        self._shift = lennard_jones(cutoff, sigma, epsilon)

        self._pairs = metatomic.PairListOptions(
            cutoff=cutoff,
            full_list=False,
            strict=True,
        )

    def capabilities(self):
        energy = metatomic.Quantity(name="energy", unit="kJ/mol", sample_kind="system")

        return metatomic.ModelCapabilities(
            atomic_types=[18],
            interaction_range=self._cutoff,
            length_unit="angstrom",
            supported_devices=["cpu"],
            dtype="float64",
            outputs=[energy],
        )

    def metadata(self):
        return metatomic.ModelMetadata(name="Lennard-Jones argon (PyTorch)")

    def requested_pair_lists(self, requested_outputs):
        return [self._pairs]

    def forward(self, systems, selected_atoms, outputs):
        if selected_atoms is not None:
            raise ValueError("selected_atoms is not supported")

        energies = []
        for system in systems:
            vectors = system.pairs(self._pairs).values.reshape(-1, 3)
            distances = torch.linalg.norm(vectors, dim=1)

            pair_energies = lennard_jones(distances, self._sigma, self._epsilon)
            energies.append(torch.sum(pair_energies - self._shift))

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
# displaced atoms. The engine asks the model which pair lists it needs, and computes
# them with `vesin`_.
#
# .. _vesin: https://luthaf.fr/vesin/

atoms = ase.build.bulk("Ar", "fcc", a=5.26, cubic=True) * 3
atoms.rattle(stdev=0.1, seed=0)


def compute_pairs(atoms, options):
    neighbor_list = vesin.NeighborList(
        cutoff=options.cutoff,
        full_list=options.full_list,
    )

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
    energy = metatomic.Quantity(
        name="energy",
        unit="kJ/mol",
        sample_kind="system",
        gradients=["positions"],
    )

    system = metatomic.System(
        types=atoms.numbers.astype(np.int32),
        positions=atoms.positions,
        cell=atoms.cell.array,
        pbc=atoms.pbc,
        length_unit="angstrom",
    )

    for options in model.requested_pair_lists([energy]):
        system.add_pairs(options, compute_pairs(atoms, options))

    outputs = metatomic.execute_model(
        model,
        [system],
        [energy],
        check_consistency=True,
    )

    # the outputs of the PyTorch model contain torch tensors
    return outputs[0].to(array_backend="numpy").block()


numpy_energy = run(NumpyLennardJones(sigma=SIGMA, epsilon=EPSILON, cutoff=CUTOFF))
torch_energy = run(TorchLennardJones(sigma=SIGMA, epsilon=EPSILON, cutoff=CUTOFF))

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
# class and creates a ``model`` variable, such as
# ``model = NumpyLennardJones(sigma=3.405, epsilon=0.997, cutoff=7.0)``:
#
# .. code-block:: python
#
#     metatomic.load_plugin(metatomic.utils.python_plugin_path)
#     model = metatomic.load_model("lennard_jones.py", plugin_name="python")
