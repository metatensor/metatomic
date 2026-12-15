Plugin system
=============

In metatomic, models are provided by plugins. A plugin can provide a single
purpose model (i.e. Lennard-Jones for a Cu-H system), a familly of models all
sharing similar architecture (i.e. any EAM parametrization), or even any model
implemented in a given programming language (such as the Python plugin for
models defined as Python scripts).

A plugin is created with the :c:type:`MTA_REGISTER_PLUGIN` macro constructing a
:c:type:`mta_plugin_t`, see :ref:`the corresponding tutorial
<c-tutorial-plugin>` for more information.

.. doxygenstruct:: mta_plugin_t
    :members:

.. doxygendefine:: MTA_REGISTER_PLUGIN

--------------------------------------------------------------------------------

Plugins are typically distributed as shared libraries and should be loaded by
simulation engines with :c:func:`mta_load_plugin`. Loading a plugin makes all the
models it supports available in :c:func:`mta_load_model`.

.. doxygenfunction:: mta_load_plugin

.. _plugin-autoload:

Automatic plugin loading
------------------------

When :c:func:`mta_load_model` is called without a plugin name, metatomic
recognizes the models handled by plugins distributed with metatomic, and tries
to load the corresponding plugin if it is not registered yet:

- ``python`` plugin, for files ending in ``.py``, from the ``metatomic-core``
  Python package (``metatomic.utils.python_plugin_path``);
- ``torchscript`` plugin, for files exported with
  :py:meth:`metatomic_torch.TorchScriptModel.save`, from the ``metatomic-torch``
  Python package (``metatomic_torch.utils.torchscript_plugin_path``);
- ``legacy`` plugin, for files exported with
  :py:class:`metatomic_torch.AtomisticModel`, from the ``metatomic-torch``
  Python package (``metatomic_torch.utils.legacy_plugin_path``).

The path to the plugin is found by running the user's Python interpreter. This
interpreter is the first one found in the following list:

1. the ``METATOMIC_PYTHON`` environment variable, if it is set (and then only
   this interpreter is used);
2. the active virtual environment (``VIRTUAL_ENV`` environment variable);
3. the active conda environment (``CONDA_PREFIX`` environment variable);
4. ``python3`` and ``python`` in ``PATH`` (``python`` and ``py -3`` on Windows).

If the engine runs without the right environment activated, set
``METATOMIC_PYTHON`` or load the plugin explicitly with
:c:func:`mta_load_plugin`. When :c:func:`mta_load_model` is called with a plugin
name, no plugin is loaded automatically.
