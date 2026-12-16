"""
.. _python-tutorial-engine:

Writing a simulation engine
===========================

This tutorial is for developers of simulation engines written in Python. It shows
how to use any metatomic model in a minimal molecular dynamics engine: we load a
model from a plugin, use it to compute the energy and forces, and integrate the
equations of motion. We use the Lennard-Jones plugin distributed with metatomic, but
the same code works with any other plugin and model.
"""

import itertools

import matplotlib.pyplot as plt
import numpy as np
import vesin
from metatensor import Labels, TensorBlock

import metatomic


# %%
#
# Loading the model
# -----------------
#
# Models are loaded by plugins, which are shared libraries registered with
# :py:func:`metatomic.load_plugin`. A real engine would get the path to the plugin
# from its input file, here we use :py:func:`metatomic.testing.plugin_path`.
# Engines do not need to load the plugins distributed with metatomic (for Python,
# TorchScript and legacy models), since :py:func:`metatomic.load_model` loads them
# automatically (see :ref:`plugin-autoload`).
#
# :py:func:`metatomic.load_model` then asks the registered plugins to load a model.
# The Lennard-Jones plugin recognizes the name ``"metatomic-lj-model"``, and takes
# its parameters as string options. Here we use parameters for argon.

metatomic.load_plugin(metatomic.testing.plugin_path("lj"))

model = metatomic.load_model(
    load_from="metatomic-lj-model",
    options={
        "sigma": "3.405",
        "epsilon": "0.997",
        "cutoff": "7.0",
        "atomic_type": "18",
        "length_unit": "Angstrom",
        "energy_unit": "kJ/mol",
    },
)

# %%
#
# The :py:class:`metatomic.ModelCapabilities` describe what the model can compute
# and what it needs from the engine. Here we check that the model uses ``float64``,
# the type of our positions and cell, and that it computes the energy of each
# system with its gradient with respect to the positions, which gives the forces.

capabilities = model.capabilities()
assert capabilities.dtype == "float64"

assert any(
    output.name == "energy"
    and output.sample_kind == "system"
    and "positions" in output.gradients
    for output in capabilities.outputs
)

# %%
#
# Outputs, inputs and pair lists
# ------------------------------
#
# The engine describes the outputs it wants with :py:class:`metatomic.Quantity`.
# Here we ask for the total energy, together with its gradient with respect to the
# positions, which gives the forces. We ask for the energy in eV while the model
# computes it in kJ/mol, and metatomic converts it for us.

requested_outputs = [
    metatomic.Quantity(
        name="energy",
        unit="eV",
        sample_kind="system",
        gradients=["positions"],
    )
]

# %%
#
# Some models need more inputs than the types and positions, such as atomic
# charges. The engine finds them with
# :py:meth:`metatomic.BaseModel.requested_inputs`, and stores them in the system
# with :py:meth:`metatomic.System.add_custom_data`. This model needs none.

assert model.requested_inputs(requested_outputs) == []

# %%
#
# Most models also need lists of all pairs of atoms closer than a cutoff, also
# called neighbor lists, which the engine must compute. The model describes them
# with :py:class:`metatomic.PairListOptions`, giving the cutoff and whether the
# list is full (both ``i-j`` and ``j-i`` pairs) or half (only one of them). These
# options do not change during the simulation, so we ask for them once. The cutoff
# is in the model's length unit, which we convert to the engine's unit (Angstrom).

pair_lists = model.requested_pair_lists(requested_outputs)

cutoff_conversion = metatomic.unit_conversion_factor(
    capabilities.length_unit, "Angstrom"
)

# %%
#
# The atomic system
# -----------------
#
# Our engine stores the atomic configuration in numpy arrays. We create a periodic box
# of argon in the fcc structure, with three unit cells in each direction. The atomic
# types are integers chosen by the model, this one was loaded with ``"atomic_type":
# "18"``.

lattice_constant = 5.26
n_cells = 3

fcc_sites = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
    ]
)

positions = []
for origin in itertools.product(range(n_cells), repeat=3):
    for site in fcc_sites:
        positions.append(lattice_constant * (np.array(origin) + site))

positions = np.array(positions)

types = np.full(len(positions), 18, dtype=np.int32)
cell = np.diag([n_cells * lattice_constant] * 3)
pbc = np.array([True, True, True])

# %%
#
# Computing the pair lists
# ------------------------
#
# We compute the pair lists with `vesin`_. For each pair, it gives the indices of
# the two atoms ``i`` and ``j``, the cell shift ``S`` (how many cell vectors to add
# to the position of ``j``), and the distance vector ``D`` from ``i`` to this
# periodic image of ``j``. Metatomic stores them in a
# :py:class:`metatensor.TensorBlock`, with one sample per pair.
#
# .. _vesin: https://luthaf.fr/vesin/


def compute_pairs(positions, options):
    neighbor_list = vesin.NeighborList(
        cutoff=options.cutoff * cutoff_conversion,
        full_list=options.full_list,
    )

    i, j, shifts, distances = neighbor_list.compute(
        points=positions,
        box=cell,
        periodic=True,
        quantities="ijSD",
    )

    samples = Labels(
        ["first_atom", "second_atom", "cell_shift_a", "cell_shift_b", "cell_shift_c"],
        np.column_stack([i, j, shifts]).astype(np.int32),
        # do not check for uniqueness, the pair list should already be unique
        assume_unique=True,
    )

    return TensorBlock(
        values=distances.reshape(-1, 3, 1),
        samples=samples,
        components=[Labels.range("xyz", 3)],
        properties=Labels.range("distance", 1),
    )


# %%
#
# Computing the energy and forces
# -------------------------------
#
# At each step, the engine creates a :py:class:`metatomic.System` with the current
# positions, adds the pair lists, and runs the model with
# :py:func:`metatomic.execute_model`. The output contains the energy, and its
# gradient with respect to the positions, with one row per atom. The forces are
# the opposite of this gradient.


def compute_energy_forces(positions, check_consistency=False):
    system = metatomic.System(
        types=types,
        positions=positions,
        cell=cell,
        pbc=pbc,
        length_unit="Angstrom",
    )

    for options in pair_lists:
        system.add_pairs(options, compute_pairs(positions, options))

    outputs = metatomic.execute_model(
        model,
        [system],
        requested_outputs,
        check_consistency=check_consistency,
    )

    block = outputs[0].block()
    energy = block.values[0, 0]

    gradient = block.gradient("positions")
    atoms = gradient.samples.column("atom")

    forces = np.zeros_like(positions)
    forces[atoms] = -gradient.values[:, :, 0]

    return energy, forces


# %%
#
# Running molecular dynamics
# --------------------------
#
# We integrate Newton's equations of motion with the velocity Verlet algorithm,
# starting from randomly displaced atoms with zero velocities. Our units are
# Angstrom, fs, eV and u (atomic mass unit), and
# :py:func:`metatomic.unit_conversion_factor` gives the factors to compute
# accelerations and kinetic energies in these units.
#
# For the first call, ``check_consistency=True`` makes metatomic check the data
# going in and out of the model. This is slower, but catches errors while
# developing the engine.

argon_mass = 39.948
timestep = 5.0
n_steps = 200

to_acceleration = metatomic.unit_conversion_factor("eV/Angstrom/u", "Angstrom/fs^2")
to_energy = metatomic.unit_conversion_factor("u*Angstrom^2/fs^2", "eV")

rng = np.random.default_rng(seed=0)
positions = positions + rng.normal(scale=0.1, size=positions.shape)
velocities = np.zeros_like(positions)

energy, forces = compute_energy_forces(positions, check_consistency=True)

kinetic_energies = []
total_energies = []

for _ in range(n_steps):
    velocities += 0.5 * timestep * to_acceleration * forces / argon_mass
    positions = positions + timestep * velocities

    energy, forces = compute_energy_forces(positions)
    velocities += 0.5 * timestep * to_acceleration * forces / argon_mass

    kinetic_energy = 0.5 * argon_mass * to_energy * np.sum(velocities**2)

    kinetic_energies.append(kinetic_energy)
    total_energies.append(energy + kinetic_energy)

kinetic_energies = np.array(kinetic_energies)
total_energies = np.array(total_energies)

# %%
#
# Checking energy conservation
# ----------------------------
#
# Without a thermostat the total energy must stay constant, as the potential
# energy released by the displaced atoms becomes kinetic energy.

time = timestep * np.arange(1, n_steps + 1)

fig, ax = plt.subplots()
ax.plot(time, kinetic_energies, label="kinetic energy")
ax.plot(time, total_energies - total_energies[0], label="change of total energy")
ax.set_xlabel("time (fs)")
ax.set_ylabel("energy (eV)")
ax.legend()
plt.show()

# %%
#
# The total energy fluctuates much less than the kinetic energy, which is a quick
# check that the engine uses the forces and units correctly.

assert np.std(total_energies) < 1e-2 * np.std(kinetic_energies)
