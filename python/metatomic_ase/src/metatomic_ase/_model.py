from typing import Optional

import ase
import numpy as np
from ase.calculators.calculator import BaseCalculator
from metatensor import Labels, TensorBlock, TensorMap

from metatomic import ModelCapabilities, ModelMetadata, NumpyModel, Quantity, System


class ASEModel(NumpyModel):
    """
    Use any :py:mod:`ASE calculator <ase.calculators>` as a metatomic model.

    This model computes the ``"energy"`` of each system with the calculator. The
    gradients with respect to the positions (from the forces) and to the strain (from
    the stress) are available if the calculator implements ``"forces"`` and
    ``"stress"``, and the energy of each atom if it implements ``"energies"``. The
    model works in the units of ASE: Angstrom for lengths and eV for energies. The
    atomic types of the systems are used as atomic numbers.

    The calculator computes its own neighbor lists, so this model does not request
    any pair list from the engine. Computing the energy of only some atoms with
    ``selected_atoms`` (which is used among other for domain decomposition in LAMMPS) is not supported.

    .. code-block:: python

        import ase.calculators.emt

        import metatomic_ase

        model = metatomic_ase.ASEModel(ase.calculators.emt.EMT(), atomic_types=[29])
    """

    def __init__(
        self,
        calculator: BaseCalculator,
        *,
        atomic_types: list[int],
        interaction_range: float = float("inf"),
    ):
        """
        :param calculator: ASE calculator computing at least the energy
        :param atomic_types: atomic numbers of the elements supported by the
            calculator
        :param interaction_range: distance in Angstrom beyond which atoms do not
            interact with each other. This is infinite by default, since it can not
            be known for any calculator. Engines splitting the system between
            several processes need a finite range.
        """
        super().__init__()

        properties = calculator.implemented_properties
        if "energy" not in properties:
            raise ValueError(
                f"the {type(calculator).__name__} calculator can not compute energies"
            )

        gradients = []
        if "forces" in properties:
            gradients.append("positions")
        if "stress" in properties:
            gradients.append("strain")

        self._outputs = [
            Quantity(
                name="energy",
                unit="eV",
                sample_kind="system",
                gradients=gradients,
            )
        ]

        if "energies" in properties:
            self._outputs.append(
                Quantity(
                    name="energy",
                    unit="eV",
                    sample_kind="atom",
                    gradients=[],
                )
            )

        self._calculator = calculator
        self._atomic_types = list(atomic_types)
        self._interaction_range = interaction_range

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            atomic_types=self._atomic_types,
            interaction_range=self._interaction_range,
            length_unit="angstrom",
            supported_devices=["cpu"],
            dtype="float64",
            outputs=self._outputs,
        )

    def metadata(self) -> ModelMetadata:
        name = type(self._calculator).__name__

        return ModelMetadata(
            name=f"ASE calculator ({name})",
            description=f"the {name} calculator from ASE",
        )

    def execute_inner(
        self,
        systems: list[System],
        selected_atoms: Optional[Labels],
        requested_outputs: list[Quantity],
    ) -> list[TensorMap]:
        if selected_atoms is not None:
            raise ValueError("ASEModel does not support selected_atoms")

        per_atom = any(request.sample_kind == "atom" for request in requested_outputs)

        gradients = set()
        for request in requested_outputs:
            gradients.update(request.gradients)

        energies = []
        strain_gradients = []

        # the empty arrays handle an empty list of systems
        atomic_energies = [np.zeros(0)]
        positions_gradients = [np.zeros((0, 3))]

        # one calculation per system gives all the requested properties
        for system in systems:
            atoms = ase.Atoms(
                numbers=system.types,
                positions=system.positions,
                cell=system.cell,
                pbc=system.pbc,
                calculator=self._calculator,
            )

            energies.append(atoms.get_potential_energy())

            if per_atom:
                atomic_energies.append(atoms.get_potential_energies())

            if "positions" in gradients:
                positions_gradients.append(-atoms.get_forces())

            if "strain" in gradients:
                # ASE divides the strain gradient by the volume, zero without full pbc
                if not np.all(system.pbc):
                    raise ValueError(
                        "ASEModel can only compute the strain gradient of systems "
                        "periodic in all three directions"
                    )

                stress = atoms.get_stress(voigt=False)
                strain_gradients.append(stress * atoms.get_volume())

        outputs = []
        for request in requested_outputs:
            if request.sample_kind == "atom":
                outputs.append(_atomic_energy(systems, atomic_energies))
            else:
                outputs.append(
                    _energy(
                        systems,
                        request.gradients,
                        energies,
                        positions_gradients,
                        strain_gradients,
                    )
                )

        return outputs


def _energy(
    systems: list[System],
    gradients: list[str],
    energies: list[float],
    positions_gradients: list[np.ndarray],
    strain_gradients: list[np.ndarray],
) -> TensorMap:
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


def _atomic_energy(
    systems: list[System],
    atomic_energies: list[np.ndarray],
) -> TensorMap:
    samples = [
        [system_i, atom_i]
        for system_i, system in enumerate(systems)
        for atom_i in range(len(system))
    ]

    block = TensorBlock(
        values=np.concatenate(atomic_energies).reshape(-1, 1),
        samples=Labels(
            ["system", "atom"],
            np.array(samples, dtype=np.int32).reshape(-1, 2),
        ),
        components=[],
        properties=Labels.range("energy", 1),
    )

    return TensorMap(Labels.range("_", 1), [block])
