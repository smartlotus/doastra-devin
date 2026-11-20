"""Isolated research prototypes; not imported by the historical experiment runners."""
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)
