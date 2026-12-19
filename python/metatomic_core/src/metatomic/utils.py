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
Path to the metatomic plugin loading models defined in Python scripts. Load it
with :c:func:`mta_load_plugin`, then load a Python script defining a ``model``
variable with :c:func:`mta_load_model`.
"""


try:
    from ._external import EXTERNAL_METATOMIC_PREFIX as _METATOMIC_PREFIX
except ImportError:
    _METATOMIC_PREFIX = _HERE

if sys.platform == "win32":
    dftd3_plugin_path = os.path.join(
        _METATOMIC_PREFIX, "bin", "metatomic-dftd3-plugin.so"
    )
else:
    dftd3_plugin_path = os.path.join(
        _METATOMIC_PREFIX, "libexec", "metatomic", "metatomic-dftd3-plugin.so"
    )
"""
Path to the metatomic plugin adding a DFT-D3(BJ) dispersion correction to another
model, used by :py:class:`metatomic.DFTD3`.
"""
