"""Real PyOpenGL OSMesa binding; only its library loading visibility differs."""
import ctypes
from OpenGL.platform.osmesa import OSMesaPlatform
from OpenGL.platform import baseplatform,ctypesloader
from extensions.can_r2.scoped_local_loader_v1 import record,verify_local


class LocalOSMesaPlatform(OSMesaPlatform):
    @baseplatform.lazy_property
    def GL(self):
        record('PLATFORM_GL_LOAD_ENTER',requested_mode=int(ctypes.RTLD_LOCAL))
        # Same original loader, SONAME, binary and ctypes type; no fake DLL.
        dll=ctypesloader.loadLibrary(ctypes.cdll,'OSMesa',mode=ctypes.RTLD_LOCAL)
        verify_local('PLATFORM_GL_LOAD_RETURN',requested_mode=int(ctypes.RTLD_LOCAL),actual_dll_name=str(dll._name))
        return dll
