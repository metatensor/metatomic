Plugin system
=============

In metatomic, models are provided by plugins, which are shared libraries registered with
metatomic at runtime. Simulation engines load plugins with
:cpp:func:`metatomic::load_plugin`, and then load models from any of the registered
plugins with :cpp:func:`metatomic::load_model`. The plugins distributed with
metatomic are loaded automatically when needed (see :ref:`plugin-autoload`). See
:ref:`this tutorial <cxx-tutorial-engine>` for an example.

.. doxygenfunction:: metatomic::load_plugin

.. doxygenfunction:: metatomic::load_model

--------------------------------------------------------------------------------

A plugin written in C++ is defined with the :c:macro:`MTA_REGISTER_CXX_PLUGIN` macro,
which takes a function creating models as :cpp:class:`metatomic::BaseModel`. This macro
must be used once in the shared library of the plugin.

.. doxygendefine:: MTA_REGISTER_CXX_PLUGIN
