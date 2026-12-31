try:
    from ._version import version as __version__
except ModuleNotFoundError:
    __version__ = '0.0.0'

from .wferrors import *


def __getattr__(name):
    # Node models are made on first access, see ``wferrors.__getattr__``
    return getattr(wferrors, name)
