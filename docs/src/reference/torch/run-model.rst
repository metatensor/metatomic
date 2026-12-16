Executing models
================

Exported models
---------------

Models exported with :py:meth:`TorchScriptModel.save` can be loaded by any
engine using the metatomic API through the ``torchscript`` plugin, and executed
with :c++:func:`metatomic::execute_model` or :c:func:`mta_execute_model`.

The plugin is a shared library installed in
``<prefix>/libexec/metatomic/metatomic-torchscript-plugin.so`` (in
``<prefix>/bin`` on Windows). The Python package gives its path as
``metatomic_torch.utils.torchscript_plugin_path``:

.. code-block:: bash

    python -c "import metatomic_torch; print(metatomic_torch.utils.torchscript_plugin_path)"

:c:func:`mta_load_model` loads this plugin automatically for exported models. If
it can not find the plugin (see :ref:`plugin-autoload`), load this path with
:c:func:`mta_load_plugin` first. The plugin accepts two options:

- ``extensions_directory``: the directory containing the TorchScript extensions
  required by the model;
- ``device``: the device on which to run the model, for example ``"cpu"`` or
  ``"cuda:1"``. The systems are moved to this device, and the outputs are moved
  back to the device of the systems. Engines can then keep all their data on the
  CPU, even if the model only runs on a GPU. Without this option, the model runs
  on the device of the systems.

All other options are given to the model, see
:py:meth:`metatomic_torch.TorchScriptModel.set_options`.

.. _legacy-plugin:

Legacy models
-------------

Legacy models exported with :py:class:`metatomic_torch.AtomisticModel` as a
``.pt`` file can be loaded by any engine using the metatomic API through the
``legacy`` plugin, and executed with :c++:func:`metatomic::execute_model` or
:c:func:`mta_execute_model`.

The plugin is a shared library installed in
``<prefix>/libexec/metatomic/metatomic-legacy-plugin.so`` (in ``<prefix>/bin``
on Windows). The Python package gives its path as
``metatomic_torch.utils.legacy_plugin_path``:

.. code-block:: bash

    python -c "import metatomic_torch; print(metatomic_torch.utils.legacy_plugin_path)"

The plugin recognizes the files exported by
:py:class:`metatomic_torch.AtomisticModel` with metatomic-torch v0.1, and
:c:func:`mta_load_model` loads it automatically for these files. If it can not
find the plugin (see :ref:`plugin-autoload`), load this path with
:c:func:`mta_load_plugin` first. The plugin accepts two options:

- ``extensions_directory``: the directory containing the TorchScript extensions
  required by the model;
- ``device``: the device on which to run the model, for example ``"cpu"`` or
  ``"cuda:1"``. The systems are moved to this device, and the outputs are moved
  back to the device of the systems. Engines can then keep all their data on the
  CPU, even if the model only runs on a GPU. Without this option, the model runs
  on the device of the systems.

.. code-block:: cpp

    #include <metatomic.hpp>

    auto model = metatomic::load_model(
        "model.pt", R"({"extensions_directory": "extensions/"})"
    );

    auto energy = metatomic::Quantity::builder()
        .name("energy")
        .unit("eV")
        .sample_kind(metatomic::SampleKind::System)
        .gradients({metatomic::Gradients::Positions})
        .build();

    // the engine creates the systems, and adds the pairs requested by
    // `model.requested_pair_lists()` to them
    auto outputs = metatomic::execute_model(
        model, systems, std::nullopt, {energy}, /*check_consistency=*/ false
    );

Gradients with respect to ``"positions"`` and ``"strain"`` of per-system
energies and custom quantities are computed with autograd, and explicit
gradients declared by the model are used as-is.
