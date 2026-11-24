.. _feature-quantity:

Features
^^^^^^^^

Features are numerical vectors representing a given structure or
atom/atom-centered environment in an abstract n-dimensional space. They are also
sometimes called descriptors, representations, embeddings, *etc.*

Features can be computed with an analytical expression (for example `SOAP
power spectrum`_, `atom-centered symmetry functions`_, …), or learned indirectly
by a neural-network or a similar machine learning construct.

.. _SOAP power spectrum: https://doi.org/10.1103/PhysRevB.87.184115
.. _Atom-centered symmetry functions: https://doi.org/10.1063/1.3553717

In metatomic models, they are associated with the ``"feature"`` or
``"feature/<variant>"`` name (see :ref:`quantity-variants`), and must have the
following metadata:

.. list-table:: Metadata for ``"feature"``
  :widths: 2 3 7
  :header-rows: 1

  * - Metadata
    - Names
    - Description

  * - keys
    - ``"_"``
    - the keys must have a single dimension named ``"_"``, with a single entry
      set to ``0``. The ``"feature"`` quantity is always represented as a
      :py:class:`metatensor_torch.TensorMap` with a single block.

  * - samples
    - ``["system", "atom"]`` or ``["system"]``
    - the samples should be named ``["system", "atom"]`` for per-atom quantities;
      or ``["system"]`` for per-system quantities.

      ``"system"`` must range from 0 to the number of systems given as input
      to the model. ``"atom"`` must range between 0 and the number of
      atoms/particles in the corresponding system. If ``selected_atoms`` is
      provided, then only the selected atoms for each system should be part of
      the samples.

  * - components
    -
    - the ``"feature"`` quantity must not have any components.

  * - properties
    -
    - the ``"feature"`` quantity can have arbitrary properties.

.. note::
  Features are typically handled without a unit, so the ``"unit"`` field of
  :py:func:`metatomic_torch.ModelOutput` is typically left empty.


.. _feature-quantity-gradients:

Gradients of the ``"feature"`` quantity
---------------------------------------

The ``"feature"`` quantity can contain the following gradients:

- **"positions"** (:math:`r_j`) gradients contain the derivatives of the
  features :math:`f_i` with respect to the positions of the atoms.

  .. math::

      \frac{\partial f_i}{\partial r_j}

.. list-table:: Metadata for positions gradients of the ``"feature"``
  :widths: 2 3 7
  :header-rows: 1

  * - Metadata
    - Names
    - Description

  * - samples
    - ``["sample", "system", "atom"]``
    - ``"sample"`` indicates which of the values samples we are taking the
      gradient of (:math:`i` in the equation above), and ``("system", "atom")``
      indicates which of the atom's positions we are taking the gradients with
      respect to (:math:`j` in the equation above).

  * - components
    - ``"xyz"``
    - there must be a single component named ``"xyz"`` with values 0, 1, 2;
      indicating the direction of the displacement of the atom in the gradient
      samples.

  * - properties
    -
    - the same properties as the ``"feature"`` values.

- **"strain"** (:math:`\epsilon`) gradients contain the derivatives of the
  features with respect to a strain of the whole system, which deforms positions
  and cell as :math:`r \to r (1 + \epsilon)`, with positions as row vectors.

  .. math::

    \frac{\partial f_i}{\partial \epsilon}

.. list-table:: Metadata for strain gradients of the ``"feature"``
  :widths: 2 3 7
  :header-rows: 1

  * - Metadata
    - Names
    - Description

  * - samples
    - ``"sample"``
    - There is a single gradient sample dimension, ``"sample"`` indicating which
      of the values samples we are taking the gradient of.

  * - components
    - ``["xyz_1", "xyz_2"]``
    - Both ``"xyz_1"`` and ``"xyz_2"`` have values ``[0, 1, 2]``, and correspond
      to the two axes of the 3x3 strain matrix :math:`\epsilon`.

  * - properties
    -
    - the same properties as the ``"feature"`` values.


``"feature"`` as model output
-----------------------------

The following simulation engines can use the ``"feature"`` quantity as an
output:

.. grid:: 1 3 3 3

  .. grid-item-card::
    :text-align: center
    :padding: 1
    :link: engine-ase
    :link-type: ref

    |ase-logo|

  .. grid-item-card::
    :text-align: center
    :padding: 1
    :link: engine-chemiscope
    :link-type: ref

    |chemiscope-logo|

  .. grid-item-card::
    :text-align: center
    :padding: 1
    :link: engine-plumed
    :link-type: ref

    |plumed-logo|
