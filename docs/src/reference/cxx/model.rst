Model
=====

Custom models are defined in C++ by inheriting from :cpp:class:`metatomic::BaseModel`
and implementing its virtual functions. Models loaded from a plugin (see
:cpp:func:`metatomic::load_model`) are represented by
:cpp:class:`metatomic::ExternalModel`. All models are executed through
:cpp:func:`metatomic::execute_model`. See :ref:`this tutorial <cxx-tutorial-load-model>`
for an example loading and running a model.

--------------------------------------------------------------------------------

.. doxygenclass:: metatomic::BaseModel
   :members:

.. doxygenclass:: metatomic::ExternalModel
   :members:

.. doxygenfunction:: metatomic::execute_model

.. doxygenfunction:: metatomic::format_metadata

Streams
^^^^^^^

On devices with asynchronous execution (GPUs), :cpp:func:`metatomic::execute_model`
takes a ``stream`` parameter, used to order the work done by metatomic and by the model
with the work done by the caller. See the :ref:`C API documentation <c-streams>` for the
possible values of this parameter, and the guarantees given by metatomic.

.. doxygenfunction:: metatomic::stream_synchronize

--------------------------------------------------------------------------------

.. doxygenclass:: metatomic::Quantity
   :members:

.. doxygenenum:: metatomic::SampleKind

.. doxygenenum:: metatomic::Gradients

.. doxygenclass:: metatomic::ModelMetadata
   :members:

.. doxygenclass:: metatomic::ModelCapabilities
    :members:
