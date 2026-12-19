System
======

.. currentmodule:: metatomic

The following classes store atomistic systems passed to a metatomic model, and
the options used to request pair lists (neighbor lists) for those systems.

.. autoclass:: System
   :members:

.. autoclass:: PairListOptions
   :members:

The following function converts systems from other libraries (ASE, chemfiles and
PySCF) to :py:class:`System`.

.. autofunction:: systems_from

.. autoclass:: IntoSystem
