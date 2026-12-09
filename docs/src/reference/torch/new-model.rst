.. _model-interface:

Defining new models
===================

.. currentmodule:: metatomic_torch

Models that can be exported to TorchScript should be defined by subclassing
:py:class:`TorchScriptModel`. These models can be used from Python with
:py:func:`metatomic.execute_model`, and saved to a ``.pt`` file with
:py:meth:`TorchScriptModel.save`.

.. autoclass:: TorchScriptModel
   :members: capabilities, metadata, requested_pair_lists, requested_inputs,
      forward, set_options, save
