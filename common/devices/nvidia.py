"""Small CUDA driver and NVML bindings. No Python driver package is required."""

import ctypes as C
from contextlib import contextmanager

U = C.c_uint
Q = C.c_ulonglong


class Memory(C.Structure):
    _fields_ = [("total", Q), ("free", Q), ("used", Q)]


class Util(C.Structure):
    _fields_ = [("gpu", U), ("mem", U)]


class Violation(C.Structure):
    _fields_ = [("referencetime", Q), ("violationtime", Q)]


def read(lib, key, dev, *args, T=U):
    v = T()
    try:
        fn = getattr(lib, "nvmlDeviceGet" + key)
        if fn(dev, *args, C.byref(v)) == 0:
            return v.value if hasattr(v, "value") else v
    except AttributeError:
        pass
    return None


def watts(x):
    return None if x is None else x / 1000


def process_count(lib, dev):
    n = U()
    for ver in ("_v3", "_v2", ""):
        fn = getattr(lib, "nvmlDeviceGetComputeRunningProcesses" + ver, None)
        if fn and fn(dev, C.byref(n), None) in (0, 7):
            return n.value
    return None


def require_success(status, operation):
    if status != 0:
        raise RuntimeError(f"{operation} failed with status {status}")


@contextmanager
def nvml():
    lib = C.CDLL("libnvidia-ml.so.1")
    require_success(lib.nvmlInit_v2(), "nvmlInit")
    try:
        yield lib
    finally:
        lib.nvmlShutdown()


def devices(lib):
    n = U()
    require_success(lib.nvmlDeviceGetCount_v2(C.byref(n)), "nvmlDeviceGetCount")
    for idx in range(n.value):
        h = C.c_void_p()
        require_success(lib.nvmlDeviceGetHandleByIndex_v2(idx, C.byref(h)), "nvmlDeviceGetHandleByIndex")
        uid = C.create_string_buffer(96)
        require_success(lib.nvmlDeviceGetUUID(h, uid, 96), "nvmlDeviceGetUUID")
        yield uid.value.decode(), h


def uid_by_cuda(rank):
    import uuid

    cuda = C.CDLL("libcuda.so.1")
    require_success(cuda.cuInit(0), "cuInit")
    dev = C.c_int()
    require_success(cuda.cuDeviceGet(C.byref(dev), rank), "cuDeviceGet")
    ident = (C.c_ubyte * 16)()
    require_success(cuda.cuDeviceGetUuid(C.byref(ident), dev), "cuDeviceGetUuid")
    bus = C.create_string_buffer(64)
    require_success(cuda.cuDeviceGetPCIBusId(bus, 64, dev), "cuDeviceGetPCIBusId")
    return "GPU-" + str(uuid.UUID(bytes=bytes(ident))), bus.value.decode()
