from typing import Optional

import ase
import numpy as np
from ase.calculators.calculator import BaseCalculator
from metatensor import Labels, TensorBlock, TensorMap

from .._capabilities import ModelCapabilities
from .._metadata import ModelMetadata
from .._quantity import Quantity
from .._system import System
from ._numpy import NumpyModel


class ASEModel(NumpyModel):
    """
    Use any :py:mod:`ASE calculator <ase.calculators>` as a metatomic model.

    This model computes the ``"energy"`` of each system with the calculator, together
    with its gradients with respect to the positions (from the forces) and to the
    strain (from the stress). It works in the units of ASE: Angstrom for lengths and
    eV for energies. The atomic types of the systems are used as atomic numbers.

    The calculator computes its own neighbor lists, so this model does not request
    any pair list from the engine. Computing the energy of only some atoms with
    ``selected_atoms`` is not supported.

    .. code-block:: python

        import ase.calculators.emt

        import metatomic

        model = metatomic.ASEModel(ase.calculators.emt.EMT(), atomic_types=[29])
    """

    def __init__(
        self,
        calculator: BaseCalculator,
        *,
        atomic_types: list[int],
        interaction_range: float = float("inf"),
    ):
        """
        :param calculator: ASE calculator computing the energy, forces and stress
        :param atomic_types: atomic numbers of the elements supported by the
            calculator
        :param interaction_range: distance in Angstrom beyond which atoms do not
            interact with each other. This is infinite by default, since it can not
            be known for any calculator. Engines splitting the system between
            several processes need a finite range.
        """
        super().__init__()

        self._calculator = calculator
        self._atomic_types = list(atomic_types)
        self._interaction_range = interaction_range

    def capabilities(self) -> ModelCapabilities:
        energy = Quantity(
            name="energy",
            unit="eV",
            sample_kind="system",
            gradients=["positions", "strain"],
        )

        return ModelCapabilities(
            atomic_types=self._atomic_types,
            interaction_range=self._interaction_range,
            length_unit="angstrom",
            supported_devices=["cpu"],
            dtype="float64",
            outputs=[energy],
        )

    def metadata(self) -> ModelMetadata:
        name = type(self._calculator).__name__

        return ModelMetadata(
            name=f"ASE calculator ({name})",
            description=f"energy, forces and stress from the {name} ASE calculator",
        )

    def execute_inner(
        self,
        systems: list[System],
        selected_atoms: Optional[Labels],
        requested_outputs: list[Quantity],
    ) -> list[TensorMap]:
        if selected_atoms is not None:
            raise ValueError("ASEModel does not support selected_atoms")

        # the only output in the capabilities is the energy
        outputs = []
        for request in requested_outputs:
            outputs.append(self._energy(systems, request.gradients))

        return outputs

    def _energy(self, systems: list[System], gradients: list[str]) -> TensorMap:
        energies = []
        strain_gradients = []

        # the empty array handles an empty list of systems
        positions_gradients = [np.zeros((0, 3))]

        for system in systems:
            atoms = ase.Atoms(
                numbers=system.types,
                positions=system.positions,
                cell=system.cell,
                pbc=system.pbc,
                calculator=self._calculator,
            )

            energies.append(atoms.get_potential_energy())

            if "positions" in gradients:
                positions_gradients.append(-atoms.get_forces())

            # ASE gives the stress as the strain gradient divided by the volume
            if "strain" in gradients:
                if not np.all(system.pbc):
                    raise ValueError(
                        "ASEModel can only compute the strain gradient of systems "
                        "periodic in all three directions"
                    )

                stress = atoms.get_stress(voigt=False)
                strain_gradients.append(stress * atoms.get_volume())

        block = TensorBlock(
            values=np.array(energies, dtype=np.float64).reshape(-1, 1),
            samples=Labels.range("system", len(systems)),
            components=[],
            properties=Labels.range("energy", 1),
        )

        if "positions" in gradients:
            samples = [
                [system_i, system_i, atom_i]
                for system_i, system in enumerate(systems)
                for atom_i in range(len(system))
            ]

            block.add_gradient(
                "positions",
                TensorBlock(
                    values=np.concatenate(positions_gradients).reshape(-1, 3, 1),
                    samples=Labels(
                        ["sample", "system", "atom"],
                        np.array(samples, dtype=np.int32).reshape(-1, 3),
                    ),
                    components=[Labels.range("xyz", 3)],
                    properties=Labels.range("energy", 1),
                ),
            )

        if "strain" in gradients:
            block.add_gradient(
                "strain",
                TensorBlock(
                    values=np.array(strain_gradients).reshape(-1, 3, 3, 1),
                    samples=Labels.range("sample", len(systems)),
                    components=[Labels.range("xyz_1", 3), Labels.range("xyz_2", 3)],
                    properties=Labels.range("energy", 1),
                ),
            )

        return TensorMap(Labels.range("_", 1), [block])
