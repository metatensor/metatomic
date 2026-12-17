.. _engine-ase:

ASE
===

.. list-table::
   :header-rows: 1

   * - Official website
     - How is metatomic supported?
   * - https://ase-lib.org/
     - Via the ``metatomic-ase`` package

Supported model outputs
^^^^^^^^^^^^^^^^^^^^^^^

.. py:currentmodule:: metatomic_ase

- the :ref:`energy <energy-quantity>`, non-conservative :ref:`forces
  <non-conservative-force-quantity>` and :ref:`stress
  <non-conservative-stress-quantity>` including their :ref:`variants
  <quantity-variants>` are supported and fully integrated with ASE calculator
  interface (i.e. :py:meth:`ase.Atoms.get_potential_energy`,
  :py:meth:`ase.Atoms.get_forces`, …);
- arbitrary outputs can be computed for any :py:class:`ase.Atoms` using
  :py:meth:`MetatomicCalculator.run_model`;


How to install the code
^^^^^^^^^^^^^^^^^^^^^^^

The code is available in the ``metatomic-ase`` package, which can be installed
using ``pip install metatomic-ase``.

How to use the code
^^^^^^^^^^^^^^^^^^^

:py:class:`metatomic_ase.MetatomicCalculator` supports all the features
described above, and is designed to be used as a drop-in replacement for any ASE
calculator in any ASE workflow. You can also check the :ref:`corresponding
tutorial <atomistic-tutorial-md>`. To compute rotationally-averaged energies,
forces, and stresses with non-equivariant architectures, wrap the model with
:py:meth:`metatomic.torch.o3.SymmetrizedModel.wrap` before passing it to the
calculator.

The calculator runs any :py:class:`metatomic.BaseModel`, for example a
:py:class:`metatomic.NumpyModel` or :py:class:`metatomic.TorchModel`, or a model
file loaded with :py:func:`metatomic.load_model`. Models exported with
``metatomic.torch`` (``.pt`` files) and :py:class:`metatomic_torch.AtomisticModel`
objects run through :py:class:`metatomic_torch.LegacyModel`, which requires the
``metatomic-torch`` package.

.. code-block:: python

    from metatomic import Quantity
    from metatomic_ase import MetatomicCalculator

    atoms.calc = MetatomicCalculator("model.pt")
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()

    # compute other outputs, in the same order as the requests
    (per_atom,) = atoms.calc.run_model(
        atoms, [Quantity(name="energy", unit="eV", sample_kind="atom")]
    )

The other way around, :py:class:`metatomic_ase.ASEModel` uses any ASE calculator
as a metatomic model, which can then run in any engine supporting metatomic.

.. _ase-integration-api:

API documentation
-----------------

.. _calculator: https://docs.ase-lib.org/ase/calculators/calculators.html

.. autoclass:: metatomic_ase.MetatomicCalculator
    :show-inheritance:
    :members:

.. autoclass:: metatomic_ase.ASEModel
    :show-inheritance:
