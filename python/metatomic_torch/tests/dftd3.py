import os
import re
from typing import Dict, List, Optional

import ase.build
import numpy as np
import pytest
import torch
import vesin.metatomic
from metatensor.torch import Labels, TensorBlock, TensorMap

from metatomic.torch import (  # noqa: E402
    AtomisticModel,
    ModelCapabilities,
    ModelEvaluationOptions,
    ModelMetadata,
    ModelOutput,
    System,
    load_atomistic_model,
    systems_to_torch,
    unit_conversion_factor,
)
from metatomic.torch.dftd3 import DFTD3  # noqa: E402


ATOMIC_NUMBER = 18
D3_CUTOFF = 5.0

# 5-point reference grid matching the standard Grimme tables.
_REF_GRID = 5

# Energy, forces, and stress reference values for a single snapshot of 64 Ar atoms with
# the artificial D3 parameters defined in _d3_params() and damping parameters `{"a1":
# 0.4, "a2": 4.0, "s8": 1.0}`. Calculated by tad-dftd3 with the same parameters.
_D3_REFERENCE = {
    "default": {
        "energy": -4.557688784512186,
        "forces": np.array(
            [
                [-0.00726508070174851, 0.00421613323677529, 0.00713047350689955],
                [0.00444419132651295, -0.0138453480050549, -0.00191253781443601],
                [-0.00308607387021654, 0.01232699781381951, 0.00900597104085257],
                [-0.00610167736545015, 0.00276299380227561, -0.00353193039472426],
                [0.01260083353435382, -0.00614033346641161, 0.00477616628028993],
                [-0.00043465811545061, 0.00566025704614823, 0.00934931094503733],
                [-0.00772758165588948, 0.00030335892908554, -0.01598145511929504],
                [0.00775120111007042, -0.02001380204825312, -0.00881644834538752],
                [0.0040023123129326, 0.00240434690975679, -0.01750620395815836],
                [0.00102021733779979, 0.00279214703020113, 0.00530657675982078],
                [0.00168171921365183, 0.00178250547909488, 0.00274908781463904],
                [0.00679706473916125, -0.0127589706130313, -0.0089965376824202],
                [0.00913127902302183, 0.01302685144580063, 0.00685386705634312],
                [0.01109794534808769, -0.00438573870534469, -0.0053358145115363],
                [-0.01208514260862648, 0.01365753638264123, 0.01206812791952485],
                [-0.01362855558638936, -0.00146861040263824, 0.00906093284477281],
                [0.00666587625609256, -0.00157434351635681, 0.00157821155234659],
                [-0.00371968595647699, -0.00444630226580355, -0.00021902175920297],
                [0.00791739330252776, 0.00810729776920197, -0.00481271020086399],
                [-0.00212081385321295, -0.00873496197538598, -0.00383113551715393],
                [0.00020810819027938, 0.01694212346347319, 0.01154587588359852],
                [0.00102035905274625, -0.01338970052217113, -0.00740874907733129],
                [-0.00809861648157284, 0.0039800283781339, -0.00353126147783306],
                [-0.00614531290019489, -0.01571869766478938, -0.0011870192141982],
                [-0.00697144589551845, 0.00835972553326233, 0.00344246550272658],
                [-0.00045746125560518, -0.00053953437674736, -0.01648164832703997],
                [0.00067758271174474, 0.0046551984437648, -0.00803243988498612],
                [0.00104514491467035, -0.00015729419107496, 0.00718322804358889],
                [-0.00335313838707656, 0.00512768136258867, 0.00740313395620435],
                [-0.00709951943713622, -0.0034666077071482, -0.00246717309068727],
                [0.0081580287143527, -0.00227504064164253, 0.00462850801794592],
                [0.00407550698255931, 0.00281010307583006, 0.00797014925066365],
            ]
        ),
        "stress": np.array(
            [
                [
                    7.0830378606643353e-03,
                    1.7653051504568702e-06,
                    1.2574319088078316e-06,
                ],
                [
                    1.7653051504568702e-06,
                    7.0822819743685574e-03,
                    3.6606343262798787e-06,
                ],
                [
                    1.2574319088078316e-06,
                    3.6606343262798787e-06,
                    7.0824372365694095e-03,
                ],
            ]
        ),
    },
    "shifted": {
        "energy": -6.195052365042283,
    },
}


@pytest.fixture
def model():
    return AtomisticModel(
        ZeroEnergyModel().eval(),
        ModelMetadata(),
        ModelCapabilities(
            outputs={
                "energy": ModelOutput(
                    sample_kind="system", unit="eV", description="energy"
                ),
                "energy/shifted": ModelOutput(
                    sample_kind="system",
                    unit="eV",
                    description="energy for shifted head",
                ),
                "non_conservative_force": ModelOutput(
                    sample_kind="atom",
                    unit="eV/Angstrom",
                    description="non-conservative forces",
                ),
                "non_conservative_stress": ModelOutput(
                    sample_kind="system",
                    unit="eV/Angstrom^3",
                    description="non-conservative stress",
                ),
                "non_conservative_force/direct": ModelOutput(
                    sample_kind="atom",
                    unit="eV/Angstrom",
                    description="non-conservative force head",
                ),
                "non_conservative_stress/direct": ModelOutput(
                    sample_kind="system",
                    unit="eV/Angstrom^3",
                    description="non-conservative stress head",
                ),
            },
            atomic_types=[ATOMIC_NUMBER],
            interaction_range=0.0,
            length_unit="Angstrom",
            supported_devices=["cpu", "cuda"],
            dtype="float64",
        ),
    )


@pytest.fixture
def model_with_atomic_energy():
    return AtomisticModel(
        ZeroEnergyModel().eval(),
        ModelMetadata(),
        ModelCapabilities(
            outputs={
                "energy": ModelOutput(
                    sample_kind="atom", unit="eV", description="atomic energy"
                ),
            },
            atomic_types=[ATOMIC_NUMBER],
            interaction_range=0.0,
            length_unit="Angstrom",
            supported_devices=["cpu", "cuda"],
            dtype="float64",
        ),
    )


ENSEMBLE_SIZE = 4


class ZeroEnergyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # TorchScript cannot read module-level globals
        self.ensemble_size = ENSEMBLE_SIZE

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels] = None,
    ) -> Dict[str, TensorMap]:
        results = torch.jit.annotate(Dict[str, TensorMap], {})

        values = torch.jit.annotate(List[torch.Tensor], [])
        for system in systems:
            values.append((system.positions.sum() + system.cell.sum()) * 0.0)

        if len(values) == 0:
            raise ValueError("ZeroEnergyModel requires at least one system")

        device = values[0].device
        system_labels = Labels(
            "system",
            torch.arange(len(values), dtype=torch.int64, device=device).reshape(-1, 1),
        )
        keys = Labels("_", torch.tensor([[0]], dtype=torch.int64, device=device))
        base_values = torch.stack(values, dim=0).reshape(-1, 1)
        for name in outputs:
            if name == "energy" or name == "energy/shifted":
                properties = Labels(
                    "energy", torch.tensor([[0]], dtype=torch.int64, device=device)
                )
                output = outputs[name]

                if output.sample_kind == "system":
                    output_values = base_values.clone()
                    if name == "energy/shifted":
                        output_values = 0.1 + output_values

                    block = TensorBlock(
                        values=output_values,
                        samples=system_labels,
                        components=torch.jit.annotate(List[Labels], []),
                        properties=properties,
                    )

                elif output.sample_kind == "atom":
                    atomic_values = torch.jit.annotate(List[torch.Tensor], [])
                    atomic_samples = torch.jit.annotate(List[torch.Tensor], [])
                    for i, system in enumerate(systems):
                        n_atoms = system.positions.shape[0]
                        atom_indices = torch.arange(
                            n_atoms, dtype=torch.int64, device=device
                        )
                        if selected_atoms is not None:
                            selected_values = selected_atoms.values.to(torch.int64)
                            mask = selected_values[:, 0] == i
                            atom_indices = selected_values[mask, 1]

                        values_i = (
                            system.positions.index_select(0, atom_indices).sum(
                                dim=1, keepdim=True
                            )
                            * 0.0
                        )
                        if name == "energy/shifted":
                            values_i = 0.1 + values_i
                        atomic_values.append(values_i)
                        atomic_samples.append(
                            torch.cat(
                                [
                                    torch.full(
                                        (atom_indices.shape[0], 1),
                                        i,
                                        dtype=torch.int64,
                                        device=device,
                                    ),
                                    atom_indices.reshape(-1, 1),
                                ],
                                dim=1,
                            )
                        )

                    block = TensorBlock(
                        values=torch.cat(atomic_values, dim=0),
                        samples=Labels(
                            ["system", "atom"], torch.cat(atomic_samples, dim=0)
                        ),
                        components=torch.jit.annotate(List[Labels], []),
                        properties=properties,
                    )

                else:
                    raise ValueError("unsupported energy sample kind")

                blocks = torch.jit.annotate(List[TensorBlock], [block])
                results[name] = TensorMap(keys, blocks)

            elif name == "non_conservative_force" or name.startswith(
                "non_conservative_force/"
            ):
                force_values = torch.jit.annotate(List[torch.Tensor], [])
                force_samples = torch.jit.annotate(List[torch.Tensor], [])
                for i, system in enumerate(systems):
                    n_atoms = system.positions.shape[0]
                    atom_indices = torch.arange(
                        n_atoms, dtype=torch.int64, device=device
                    )
                    if selected_atoms is not None:
                        selected_values = selected_atoms.values.to(torch.int64)
                        mask = selected_values[:, 0] == i
                        atom_indices = selected_values[mask, 1]

                    force_values.append(
                        system.positions.index_select(0, atom_indices) * 0.0
                    )
                    force_samples.append(
                        torch.cat(
                            [
                                torch.full(
                                    (atom_indices.shape[0], 1),
                                    i,
                                    dtype=torch.int64,
                                    device=device,
                                ),
                                atom_indices.reshape(-1, 1),
                            ],
                            dim=1,
                        )
                    )

                block = TensorBlock(
                    values=torch.cat(force_values, dim=0).unsqueeze(-1),
                    samples=Labels(["system", "atom"], torch.cat(force_samples, dim=0)),
                    components=[
                        Labels(
                            "xyz",
                            torch.arange(3, dtype=torch.int64, device=device).reshape(
                                -1, 1
                            ),
                        )
                    ],
                    properties=Labels(
                        "non_conservative_force",
                        torch.tensor([[0]], dtype=torch.int64, device=device),
                    ),
                )
                blocks = torch.jit.annotate(List[TensorBlock], [block])
                results[name] = TensorMap(keys, blocks)

            elif name == "non_conservative_stress" or name.startswith(
                "non_conservative_stress/"
            ):
                stress_values = torch.jit.annotate(List[torch.Tensor], [])
                for system in systems:
                    stress_values.append(
                        torch.zeros((3, 3), dtype=base_values.dtype, device=device)
                        + system.cell.sum() * 0.0
                    )

                block = TensorBlock(
                    values=torch.stack(stress_values, dim=0).unsqueeze(-1),
                    samples=system_labels,
                    components=[
                        Labels(
                            "xyz_1",
                            torch.arange(3, dtype=torch.int64, device=device).reshape(
                                -1, 1
                            ),
                        ),
                        Labels(
                            "xyz_2",
                            torch.arange(3, dtype=torch.int64, device=device).reshape(
                                -1, 1
                            ),
                        ),
                    ],
                    properties=Labels(
                        "non_conservative_stress",
                        torch.tensor([[0]], dtype=torch.int64, device=device),
                    ),
                )
                blocks = torch.jit.annotate(List[TensorBlock], [block])
                results[name] = TensorMap(keys, blocks)

            elif name == "energy_ensemble":
                # members are constant offsets of the zero energy, with (zero)
                # explicit gradients when they are requested
                dtype = base_values.dtype
                members = Labels(
                    "energy",
                    torch.arange(
                        self.ensemble_size, dtype=torch.int64, device=device
                    ).reshape(-1, 1),
                )
                offsets = 0.1 * torch.arange(
                    self.ensemble_size, dtype=dtype, device=device
                )
                block = TensorBlock(
                    values=base_values + offsets.reshape(1, -1),
                    samples=system_labels,
                    components=torch.jit.annotate(List[Labels], []),
                    properties=members,
                )
                xyz = torch.arange(3, dtype=torch.int64, device=device).reshape(-1, 1)
                gradients = outputs[name].explicit_gradients
                if "positions" in gradients:
                    samples = torch.jit.annotate(List[torch.Tensor], [])
                    for system_i, system in enumerate(systems):
                        n_atoms = system.positions.shape[0]
                        system_column = torch.full(
                            (n_atoms, 1), system_i, dtype=torch.int64, device=device
                        )
                        atom_column = torch.arange(
                            n_atoms, dtype=torch.int64, device=device
                        ).reshape(-1, 1)
                        samples.append(
                            torch.cat(
                                [system_column, system_column, atom_column], dim=1
                            )
                        )
                    sample_values = torch.cat(samples, dim=0)
                    block.add_gradient(
                        "positions",
                        TensorBlock(
                            values=torch.zeros(
                                (sample_values.shape[0], 3, self.ensemble_size),
                                dtype=dtype,
                                device=device,
                            ),
                            samples=Labels(["sample", "system", "atom"], sample_values),
                            components=[Labels("xyz", xyz)],
                            properties=members,
                        ),
                    )
                if "strain" in gradients:
                    block.add_gradient(
                        "strain",
                        TensorBlock(
                            values=torch.zeros(
                                (len(systems), 3, 3, self.ensemble_size),
                                dtype=dtype,
                                device=device,
                            ),
                            samples=Labels(
                                "sample",
                                torch.arange(
                                    len(systems), dtype=torch.int64, device=device
                                ).reshape(-1, 1),
                            ),
                            components=[Labels("xyz_1", xyz), Labels("xyz_2", xyz)],
                            properties=members,
                        ),
                    )
                results[name] = TensorMap(keys, [block])

        return results


@pytest.fixture
def atoms():
    rng = np.random.default_rng(0xDEADBEEF)
    system = ase.build.bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    system.positions += 0.15 * rng.random(system.positions.shape)
    return system


def _d3_params():
    """Synthetic D3 reference tables matching the values used to generate the
    ground-truth snapshot. The function produces a single Ar-Ar C6 of 100,
    one valid CN reference at 1.0, and rcov / r4r2 of 1.5 / 2.0.
    """
    size = ATOMIC_NUMBER + 1
    rcov = torch.zeros(size, dtype=torch.float64)
    rcov[1:] = 1.0
    rcov[ATOMIC_NUMBER] = 1.5

    r4r2 = torch.zeros(size, dtype=torch.float64)
    r4r2[1:] = 1.0
    r4r2[ATOMIC_NUMBER] = 2.0

    c6 = torch.zeros((size, size, _REF_GRID, _REF_GRID), dtype=torch.float64)
    c6[ATOMIC_NUMBER, ATOMIC_NUMBER] = 100.0

    cn_ref = torch.full((size, _REF_GRID), -1.0, dtype=torch.float64)
    # All 5 reference points share the same CN value, so the weights are
    # uniform and the effective C6 matches the per-pair (5, 5) test fixture.
    cn_ref[ATOMIC_NUMBER, :] = 1.0

    return {"rcov": rcov, "r4r2": r4r2, "c6": c6, "cn_ref": cn_ref}


def _eval(
    model,
    atoms,
    outputs,
    selected_atoms=None,
    positions_requires_grad=False,
    with_strain=False,
):
    system = systems_to_torch(
        atoms,
        dtype=torch.float64,
        positions_requires_grad=positions_requires_grad,
    )
    strain = None
    if with_strain:
        strain = torch.eye(
            3,
            dtype=system.positions.dtype,
            device=system.positions.device,
            requires_grad=True,
        )
        positions = system.positions @ strain
        if positions_requires_grad:
            positions.retain_grad()

        system = System(
            positions=positions,
            cell=system.cell @ strain,
            types=system.types,
            pbc=system.pbc,
        )

    systems = [system]

    nls = vesin.metatomic.neighbor_lists_for_model(
        "Angstrom", model, check_consistency=True
    )
    for nl in nls:
        nl.add_neighbor_list(systems)

    options = ModelEvaluationOptions(
        length_unit="Angstrom",
        outputs=outputs,
        selected_atoms=selected_atoms,
    )
    return model(systems, options, check_consistency=True), system, strain


@pytest.fixture
def model_with_energy_ensemble_gradients():
    return AtomisticModel(
        ZeroEnergyModel().eval(),
        ModelMetadata(),
        ModelCapabilities(
            outputs={
                "energy": ModelOutput(sample_kind="system", unit="eV"),
                "energy_ensemble": ModelOutput(
                    sample_kind="system",
                    unit="eV",
                    explicit_gradients=["positions", "strain"],
                ),
            },
            atomic_types=[ATOMIC_NUMBER],
            interaction_range=0.0,
            length_unit="Angstrom",
            supported_devices=["cpu"],
            dtype="float64",
        ),
    )


@pytest.mark.parametrize("periodic", [True, False])
def test_dftd3_corrects_energy_ensemble(
    atoms, model_with_energy_ensemble_gradients, periodic
):
    """Every member of the ensemble, and its explicit positions and strain
    gradients, get the D3 correction of the energy."""
    if not periodic:
        atoms.pbc = False
        atoms.cell = None
    damping = {"a1": 0.4, "a2": 4.0, "s8": 1.0}
    wrapped = DFTD3.wrap(
        model_with_energy_ensemble_gradients,
        d3_params=_d3_params(),
        damping_params={"energy": damping, "energy_ensemble": damping},
        cutoff=D3_CUTOFF,
        cn_cutoff=D3_CUTOFF,
    )
    outputs = {
        "energy": ModelOutput(sample_kind="system", unit="eV"),
        "energy_ensemble": ModelOutput(
            sample_kind="system",
            unit="eV",
            explicit_gradients=["positions", "strain"],
        ),
    }
    results, system, strain = _eval(
        wrapped, atoms, outputs, positions_requires_grad=True, with_strain=True
    )

    # the D3 energy is the corrected energy, since the base energy is zero
    d3_energy = results["energy"].block().values
    d3_positions_gradient, d3_strain_gradient = torch.autograd.grad(
        d3_energy.sum(), [system.positions, strain]
    )
    assert d3_energy.abs().item() > 0.0

    ensemble = results["energy_ensemble"].block()
    offsets = 0.1 * torch.arange(ENSEMBLE_SIZE, dtype=torch.float64)
    torch.testing.assert_close(
        ensemble.values.detach(), d3_energy.detach() + offsets.reshape(1, -1)
    )

    positions_gradient = ensemble.gradient("positions").values
    strain_gradient = ensemble.gradient("strain").values
    assert positions_gradient.shape == (len(atoms), 3, ENSEMBLE_SIZE)
    assert strain_gradient.shape == (1, 3, 3, ENSEMBLE_SIZE)
    for member in range(ENSEMBLE_SIZE):
        torch.testing.assert_close(
            positions_gradient[:, :, member], d3_positions_gradient
        )
        torch.testing.assert_close(strain_gradient[0, :, :, member], d3_strain_gradient)


def test_dftd3_rejects_explicit_gradients_with_selected_atoms(
    atoms, model_with_energy_ensemble_gradients
):
    wrapped = DFTD3.wrap(
        model_with_energy_ensemble_gradients,
        d3_params=_d3_params(),
        damping_params={"energy_ensemble": {"a1": 0.4, "a2": 4.0, "s8": 1.0}},
        cutoff=D3_CUTOFF,
        cn_cutoff=D3_CUTOFF,
    )
    outputs = {
        "energy_ensemble": ModelOutput(
            sample_kind="system", unit="eV", explicit_gradients=["positions"]
        ),
    }
    selected_atoms = Labels(["system", "atom"], torch.tensor([[0, 0], [0, 1]]))

    message = (
        "DFTD3 does not support explicit gradients of corrected energies together "
        "with selected_atoms"
    )
    with pytest.raises(NotImplementedError, match=message):
        _eval(wrapped, atoms, outputs, selected_atoms=selected_atoms)


def test_dftd3_default_cutoffs_use_grimme(model):
    """When the caller does not specify cutoffs, the wrapper must default to
    the Grimme values (50 / 25 Bohr) converted into the model's length unit
    (here Angstrom)."""
    wrapper = DFTD3.wrap(
        model,
        d3_params=_d3_params(),
        damping_params={"energy": {"a1": 0.4, "a2": 4.0, "s8": 1.0}},
    )
    BOHR_IN_ANGSTROM = unit_conversion_factor("Bohr", "Angstrom")
    nls = wrapper.requested_neighbor_lists()
    assert len(nls) == 1
    assert nls[0].requestors() == ["DFTD3"]
    assert nls[0].cutoff == pytest.approx(50.0 * BOHR_IN_ANGSTROM)


def test_dftd3_metadata():
    """The wrapper keeps the metadata of the model, adds the DFT-D3(BJ) references
    to it, and lists the corrected outputs and the cutoff in the descriptions."""
    outputs = {
        "energy": ModelOutput(
            sample_kind="system", unit="eV", description="The energy."
        ),
        "energy/shifted": ModelOutput(
            sample_kind="system", unit="eV", description="A shifted energy."
        ),
        "energy_ensemble": ModelOutput(sample_kind="system", unit="eV"),
        "non_conservative_force": ModelOutput(sample_kind="atom", unit="eV/Angstrom"),
        "non_conservative_stress": ModelOutput(
            sample_kind="system", unit="eV/Angstrom^3", description="A stress."
        ),
    }
    model = AtomisticModel(
        ZeroEnergyModel().eval(),
        ModelMetadata(
            name="base model",
            description="A base model.",
            authors=["Some One"],
            references={"model": ["https://example.com/base-model"]},
        ),
        ModelCapabilities(
            outputs=outputs,
            atomic_types=[ATOMIC_NUMBER],
            interaction_range=0.0,
            length_unit="Angstrom",
            supported_devices=["cpu"],
            dtype="float64",
        ),
    )
    damping = {"a1": 0.4, "a2": 4.0, "s8": 1.0}

    wrapped = DFTD3.wrap(
        model,
        damping_params={
            "energy": damping,
            "energy_ensemble": damping,
            "non_conservative_force": damping,
        },
        cutoff=D3_CUTOFF,
    )
    metadata = wrapped.metadata()
    assert metadata.name == "base model"
    assert metadata.authors == ["Some One"]
    assert metadata.description == (
        "A base model. The energy, energy_ensemble and non_conservative_force "
        "outputs include a DFT-D3(BJ) dispersion correction, with a 5 Angstrom "
        "cutoff."
    )
    assert metadata.references == {
        "model": ["https://example.com/base-model"],
        "architecture": [
            "DFT-D3: https://doi.org/10.1063/1.3382344",
            "Becke-Johnson damping: https://doi.org/10.1002/jcc.21759",
        ],
        "implementation": ["simple-dftd3: https://doi.org/10.21105/joss.07169"],
    }

    d3_output = "Includes a DFT-D3(BJ) dispersion correction."
    expected_descriptions = {
        "energy": f"The energy. {d3_output}",
        "energy/shifted": "A shifted energy.",
        "energy_ensemble": d3_output,
        "non_conservative_force": d3_output,
        "non_conservative_stress": "A stress.",
    }
    wrapped_outputs = wrapped.capabilities().outputs
    for name, description in expected_descriptions.items():
        assert wrapped_outputs[name].description == description
    # the outputs of the wrapped model are not modified
    model_outputs = model.capabilities().outputs
    assert model_outputs["energy"].description == "The energy."
    assert model_outputs["energy_ensemble"].description == ""

    metadata = DFTD3.wrap(
        model,
        d3_params=_d3_params(),
        damping_params={"energy/shifted": damping},
        cutoff=D3_CUTOFF,
    ).metadata()
    assert metadata.description == (
        "A base model. The energy/shifted output includes a DFT-D3(BJ) dispersion "
        "correction, with a 5 Angstrom cutoff."
    )
    # d3 parameters are custom, not from simple-dftd3, so the implementation reference
    # is not added
    assert "implementation" not in metadata.references


def test_dftd3_selected_atoms(atoms, model):
    damping = {"a1": 0.4, "a2": 4.0, "s8": 1.0}
    wrapped = DFTD3.wrap(
        model,
        d3_params=_d3_params(),
        damping_params={
            "energy": damping,
            "non_conservative_force": damping,
            "non_conservative_stress": damping,
        },
        cutoff=D3_CUTOFF,
        cn_cutoff=D3_CUTOFF,
    )

    all_atoms = Labels(
        ["system", "atom"],
        torch.tensor([[0, atom_i] for atom_i in range(len(atoms))], dtype=torch.int64),
    )
    even_atoms = Labels(
        ["system", "atom"],
        torch.tensor(
            [[0, atom_i] for atom_i in range(len(atoms)) if atom_i % 2 == 0],
            dtype=torch.int64,
        ),
    )
    odd_atoms = Labels(
        ["system", "atom"],
        torch.tensor(
            [[0, atom_i] for atom_i in range(len(atoms)) if atom_i % 2 == 1],
            dtype=torch.int64,
        ),
    )

    energy_output = {"energy": ModelOutput(sample_kind="system")}
    full_results, _, _ = _eval(wrapped, atoms, energy_output, selected_atoms=all_atoms)
    even_results, _, _ = _eval(wrapped, atoms, energy_output, selected_atoms=even_atoms)
    odd_results, _, _ = _eval(wrapped, atoms, energy_output, selected_atoms=odd_atoms)

    full = full_results["energy"].block().values.item()
    even = even_results["energy"].block().values.item()
    odd = odd_results["energy"].block().values.item()

    np.testing.assert_allclose(full, _D3_REFERENCE["default"]["energy"], rtol=1e-10)
    np.testing.assert_allclose(even + odd, full, rtol=1e-10, atol=1e-12)

    direct_outputs_even, _, _ = _eval(
        wrapped,
        atoms,
        {
            "non_conservative_force": ModelOutput(sample_kind="atom"),
        },
        selected_atoms=even_atoms,
    )
    force_block = direct_outputs_even["non_conservative_force"].block()
    assert torch.equal(force_block.samples.values.cpu(), even_atoms.values)
    np.testing.assert_allclose(
        force_block.values.squeeze(-1).detach().numpy(),
        _D3_REFERENCE["default"]["forces"][::2],
        atol=1e-10,
        rtol=1e-8,
    )


def test_dftd3_excluded_atom_types_disable_all_outputs(atoms, model):
    wrapped = DFTD3.wrap(
        model,
        d3_params=_d3_params(),
        damping_params={
            "energy": {"a1": 0.4, "a2": 4.0, "s8": 1.0},
            "non_conservative_force": {"a1": 0.4, "a2": 4.0, "s8": 1.0},
            "non_conservative_stress": {"a1": 0.4, "a2": 4.0, "s8": 1.0},
        },
        cutoff=D3_CUTOFF,
        cn_cutoff=D3_CUTOFF,
        excluded_atom_types=[ATOMIC_NUMBER],
    )

    results, system, strain = _eval(
        wrapped,
        atoms,
        {
            "energy": ModelOutput(sample_kind="system"),
            "non_conservative_force": ModelOutput(sample_kind="atom"),
            "non_conservative_stress": ModelOutput(sample_kind="system"),
        },
        positions_requires_grad=True,
        with_strain=True,
    )
    corrected_energy = float(results["energy"].block().values.item())
    results["energy"].block().values.backward()
    forces = -system.positions.grad.detach().cpu().numpy()
    stress = (strain.grad / atoms.cell.volume).detach().cpu().numpy()

    np.testing.assert_allclose(corrected_energy, 0.0, atol=1e-12)
    np.testing.assert_allclose(forces, 0.0, atol=1e-12)
    np.testing.assert_allclose(stress, 0.0, atol=1e-12)
    np.testing.assert_allclose(
        results["non_conservative_force"].block().values.squeeze(-1).detach().numpy(),
        0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        results["non_conservative_stress"]
        .block()
        .values.squeeze(-1)
        .detach()
        .numpy()[0],
        0.0,
        atol=1e-12,
    )


def test_dftd3_multiple_variants_use_independent_damping(atoms, model):
    wrapped = DFTD3.wrap(
        model,
        d3_params=_d3_params(),
        damping_params={
            "energy": {"a1": 0.4, "a2": 4.0, "s8": 1.0},
            "energy/shifted": {"a1": 0.3, "a2": 3.0, "s8": 2.0},
        },
        cutoff=D3_CUTOFF,
        cn_cutoff=D3_CUTOFF,
    )

    results, _, _ = _eval(
        wrapped,
        atoms,
        {
            "energy": ModelOutput(sample_kind="system"),
            "energy/shifted": ModelOutput(sample_kind="system"),
        },
    )
    corrected_default = float(results["energy"].block().values.item())
    corrected_shifted = float(results["energy/shifted"].block().values.item())

    expected_default = _D3_REFERENCE["default"]["energy"]
    expected_shifted = _D3_REFERENCE["shifted"]["energy"]
    np.testing.assert_allclose(
        corrected_default, expected_default, rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        corrected_shifted, expected_shifted, rtol=1e-10, atol=1e-12
    )
    assert not np.isclose(expected_default, expected_shifted)


def test_dftd3_rejects_per_atom_corrected_energy(model, atoms):
    wrapped = DFTD3.wrap(
        model,
        d3_params=_d3_params(),
        damping_params={"energy": {"a1": 0.4, "a2": 4.0, "s8": 1.0}},
        cutoff=D3_CUTOFF,
        cn_cutoff=D3_CUTOFF,
    )
    message = "this model can not compute 'energy' per atom, only globally"
    with pytest.raises(Exception, match=message):
        _eval(wrapped, atoms, {"energy": ModelOutput(sample_kind="atom")})


def test_dftd3_atomic_energy_matches_system_energy(model_with_atomic_energy, atoms):
    wrapped = DFTD3.wrap(
        model_with_atomic_energy,
        d3_params=_d3_params(),
        damping_params={"energy": {"a1": 0.4, "a2": 4.0, "s8": 1.0}},
        cutoff=D3_CUTOFF,
        cn_cutoff=D3_CUTOFF,
    )

    assert wrapped.capabilities().outputs["energy"].sample_kind == "atom"

    atom_output = {"energy": ModelOutput(sample_kind="atom")}
    results, _, _ = _eval(wrapped, atoms, atom_output)
    block = results["energy"].block()
    assert block.samples.names == ["system", "atom"]
    assert block.values.shape == (len(atoms), 1)

    atomic_energies = block.values.detach().numpy().reshape(-1)
    np.testing.assert_allclose(
        atomic_energies.sum(),
        _D3_REFERENCE["default"]["energy"],
        rtol=1e-10,
        atol=1e-12,
    )

    even_atoms = Labels(
        ["system", "atom"],
        torch.tensor(
            [[0, atom_i] for atom_i in range(len(atoms)) if atom_i % 2 == 0],
            dtype=torch.int64,
        ),
    )
    odd_atoms = Labels(
        ["system", "atom"],
        torch.tensor(
            [[0, atom_i] for atom_i in range(len(atoms)) if atom_i % 2 == 1],
            dtype=torch.int64,
        ),
    )

    even_results, _, _ = _eval(wrapped, atoms, atom_output, selected_atoms=even_atoms)
    odd_results, _, _ = _eval(wrapped, atoms, atom_output, selected_atoms=odd_atoms)

    even_block = even_results["energy"].block()
    odd_block = odd_results["energy"].block()
    assert torch.equal(even_block.samples.values.cpu(), even_atoms.values)
    assert torch.equal(odd_block.samples.values.cpu(), odd_atoms.values)

    even_atom_indices = even_block.samples.values[:, 1].cpu().numpy()
    odd_atom_indices = odd_block.samples.values[:, 1].cpu().numpy()
    np.testing.assert_allclose(
        even_block.values.detach().numpy().reshape(-1),
        atomic_energies[even_atom_indices],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        odd_block.values.detach().numpy().reshape(-1),
        atomic_energies[odd_atom_indices],
        rtol=1e-10,
    )


def test_dftd3_non_conservative_save_and_reload(tmp_path, model, atoms):
    wrapped = DFTD3.wrap(
        model,
        d3_params=_d3_params(),
        damping_params={
            "energy": {"a1": 0.4, "a2": 4.0, "s8": 1.0},
            "non_conservative_force": {"a1": 0.4, "a2": 4.0, "s8": 1.0},
            "non_conservative_stress": {"a1": 0.4, "a2": 4.0, "s8": 1.0},
        },
        cutoff=D3_CUTOFF,
        cn_cutoff=D3_CUTOFF,
    )
    outputs, _, _ = _eval(
        wrapped,
        atoms,
        {
            "energy": ModelOutput(sample_kind="system"),
            "non_conservative_force": ModelOutput(sample_kind="atom"),
        },
    )
    original_energy = float(outputs["energy"].block().values.item())
    original_forces = (
        outputs["non_conservative_force"].block().values.squeeze(-1).detach().numpy()
    )

    path = os.path.join(tmp_path, "dftd3.pt")
    wrapped.save(path)
    reloaded = load_atomistic_model(path)

    outputs, _, _ = _eval(
        reloaded,
        atoms,
        {
            "energy": ModelOutput(sample_kind="system"),
            "non_conservative_force": ModelOutput(sample_kind="atom"),
        },
    )

    reloaded_energy = float(outputs["energy"].block().values.item())
    reloaded_forces = (
        outputs["non_conservative_force"].block().values.squeeze(-1).detach().numpy()
    )

    assert np.isclose(reloaded_energy, original_energy, rtol=1e-10, atol=1e-12)
    assert np.allclose(reloaded_forces, original_forces, rtol=1e-10, atol=1e-12)

    outputs, _, _ = _eval(
        reloaded,
        atoms,
        {
            "energy": ModelOutput(sample_kind="system"),
            "non_conservative_force": ModelOutput(sample_kind="atom"),
        },
    )


@pytest.mark.parametrize(
    ("damping_params", "message"),
    [
        (
            {"energy/does_not_exist": {"a1": 0.4, "a2": 4.0, "s8": 1.0}},
            "DFTD3 cannot correct 'energy/does_not_exist': the wrapped model does not "
            "expose this output",
        ),
        (
            {"not_an_energy_key": {"a1": 0.4, "a2": 4.0, "s8": 1.0}},
            r"DFTD3 damping_params key must be 'energy[/<variant>]', "
            "'energy_ensemble[/<variant>]', 'non_conservative_force[/<variant>]' or "
            "'non_conservative_stress[/<variant>]', got 'not_an_energy_key'",
        ),
    ],
)
def test_dftd3_rejects_invalid_damping_keys(model, damping_params, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        DFTD3.wrap(
            model,
            d3_params=_d3_params(),
            damping_params=damping_params,
            cutoff=D3_CUTOFF,
            cn_cutoff=D3_CUTOFF,
        )


def test_dftd3_energy_forces_and_stress_match_reference(atoms, model):
    """The pure-PyTorch corrected energy is naturally differentiable through
    the neighbor-list distances. Verify that the autograd path
    yields conservative forces and stresses matching the frozen D3 smoke reference.
    """
    wrapped = DFTD3.wrap(
        model,
        d3_params=_d3_params(),
        damping_params={"energy": {"a1": 0.4, "a2": 4.0, "s8": 1.0}},
        cutoff=D3_CUTOFF,
        cn_cutoff=D3_CUTOFF,
    )

    results, system, strain = _eval(
        wrapped,
        atoms,
        {"energy": ModelOutput(sample_kind="system")},
        positions_requires_grad=True,
        with_strain=True,
    )
    corrected_energy = float(results["energy"].block().values.item())
    results["energy"].block().values.backward()
    wrapped_forces = -system.positions.grad.detach().cpu().numpy()
    wrapped_stress = (strain.grad / atoms.cell.volume).detach().cpu().numpy()

    np.testing.assert_allclose(
        corrected_energy, _D3_REFERENCE["default"]["energy"], rtol=1e-10, atol=1e-12
    )
    d3_forces = _D3_REFERENCE["default"]["forces"]
    d3_stress = _D3_REFERENCE["default"]["stress"]

    np.testing.assert_allclose(wrapped_forces, d3_forces, atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose(wrapped_stress, d3_stress, atol=1e-12, rtol=1e-8)

    # Shouldn't correct non-conservative outputs
    outputs, _, _ = _eval(
        wrapped,
        atoms,
        {
            "non_conservative_force": ModelOutput(sample_kind="atom"),
            "non_conservative_stress": ModelOutput(sample_kind="system"),
        },
    )

    assert torch.all(outputs["non_conservative_force"].block().values == 0.0)
    assert torch.all(outputs["non_conservative_stress"].block().values == 0.0)


def test_dftd3_non_conservative_outputs_match_d3_reference(atoms, model):
    """Non-conservative force/stress outputs get the same D3 correction as the
    conservative autograd path. The mixed modes exercise non-conservative forces with
    autograd stress and non-conservative stress with autograd forces."""
    wrapped = DFTD3.wrap(
        model,
        d3_params=_d3_params(),
        damping_params={
            "non_conservative_force": {"a1": 0.4, "a2": 4.0, "s8": 1.0},
            "non_conservative_stress": {"a1": 0.4, "a2": 4.0, "s8": 1.0},
        },
        cutoff=D3_CUTOFF,
        cn_cutoff=D3_CUTOFF,
    )
    outputs = {
        "non_conservative_force": ModelOutput(sample_kind="atom"),
        "non_conservative_stress": ModelOutput(sample_kind="system"),
    }

    results, _, _ = _eval(
        wrapped,
        atoms,
        outputs,
    )

    wrapped_forces = (
        results["non_conservative_force"].block().values.squeeze(-1).detach().numpy()
    )
    wrapped_stress = (
        results["non_conservative_stress"]
        .block()
        .values.squeeze(-1)
        .detach()
        .numpy()[0]
    )
    np.testing.assert_allclose(
        wrapped_forces,
        _D3_REFERENCE["default"]["forces"],
        atol=1e-10,
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        wrapped_stress,
        _D3_REFERENCE["default"]["stress"],
        atol=1e-12,
        rtol=1e-8,
    )


def test_dftd3_non_conservative_variant_without_energy_variant(atoms, model):
    wrapped = DFTD3.wrap(
        model,
        d3_params=_d3_params(),
        damping_params={
            "non_conservative_force/direct": {"a1": 0.4, "a2": 4.0, "s8": 1.0},
            "non_conservative_stress/direct": {"a1": 0.4, "a2": 4.0, "s8": 1.0},
        },
        cutoff=D3_CUTOFF,
        cn_cutoff=D3_CUTOFF,
    )

    outputs, _, _ = _eval(
        wrapped,
        atoms,
        {
            "non_conservative_force/direct": ModelOutput(sample_kind="atom"),
            "non_conservative_stress/direct": ModelOutput(sample_kind="system"),
        },
    )

    np.testing.assert_allclose(
        outputs["non_conservative_force/direct"]
        .block()
        .values.squeeze(-1)
        .detach()
        .numpy(),
        _D3_REFERENCE["default"]["forces"],
        atol=1e-10,
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        outputs["non_conservative_stress/direct"]
        .block()
        .values.squeeze(-1)
        .detach()
        .numpy()[0],
        _D3_REFERENCE["default"]["stress"],
        atol=1e-12,
        rtol=1e-8,
    )
