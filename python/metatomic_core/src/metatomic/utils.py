import os
import sys


_HERE = os.path.dirname(os.path.abspath(__file__))


try:
    from ._external import EXTERNAL_METATOMIC_PREFIX

    cmake_prefix_path = EXTERNAL_METATOMIC_PREFIX
    """
    Path containing the CMake configuration files for the underlying C library
    """

except ImportError:
    cmake_prefix_path = os.path.join(_HERE, "lib", "cmake")
    """
    Path containing the CMake configuration files for the underlying C library
    """


if sys.platform == "win32":
    python_plugin_path = os.path.join(_HERE, "bin", "metatomic-python-plugin.so")
else:
    python_plugin_path = os.path.join(
        _HERE, "libexec", "metatomic", "metatomic-python-plugin.so"
    )
"""
Path to the metatomic plugin loading models from Python scripts defining a
``model`` variable. :c:func:`mta_load_model` loads this plugin automatically for
``.py`` files (see :ref:`plugin-autoload`).
"""
