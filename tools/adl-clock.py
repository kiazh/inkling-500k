"""Read-only AMD ADL PMLog telemetry (clocks, temp, power, util).

Usage: python tools/adl-clock.py [samples] [interval_s]
No GPU work is submitted; this only queries the display driver's PMLog.
"""
import ctypes
import os
import sys
import time


class AdapterInfo(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_int),
        ("index", ctypes.c_int),
        ("udid", ctypes.c_char * 256),
        ("bus", ctypes.c_int),
        ("device", ctypes.c_int),
        ("function", ctypes.c_int),
        ("vendor", ctypes.c_int),
        ("name", ctypes.c_char * 256),
        ("display", ctypes.c_char * 256),
        ("present", ctypes.c_int),
        ("exists", ctypes.c_int),
        ("driver", ctypes.c_char * 256),
        ("driver_ext", ctypes.c_char * 256),
        ("pnp", ctypes.c_char * 256),
        ("os_index", ctypes.c_int),
    ]


class Sensor(ctypes.Structure):
    _fields_ = [("supported", ctypes.c_int), ("value", ctypes.c_int)]


class Metrics(ctypes.Structure):
    _fields_ = [("size", ctypes.c_int), ("sensors", Sensor * 256)]


SENSORS = {
    1: ("gfx_clk", "MHz"),
    2: ("mem_clk", "MHz"),
    8: ("edge_temp", "C"),
    19: ("gpu_util", "%"),
    23: ("asic_power", "W"),
    73: ("board_power", "W"),
    41: ("pcie_width", "lanes"),
}


def main():
    samples = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    interval = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    dll = ctypes.CDLL(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"),
                                   "System32", "atiadlxx.dll"))
    crt = ctypes.CDLL("msvcrt")
    crt.malloc.argtypes = [ctypes.c_size_t]
    crt.malloc.restype = ctypes.c_void_p
    malloc_cb = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)(crt.malloc)
    ctx = ctypes.c_void_p()
    dll.ADL2_Main_Control_Create.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                             ctypes.POINTER(ctypes.c_void_p)]
    dll.ADL2_Main_Control_Destroy.argtypes = [ctypes.c_void_p]
    dll.ADL2_Adapter_NumberOfAdapters_Get.argtypes = [ctypes.c_void_p,
                                                      ctypes.POINTER(ctypes.c_int)]
    dll.ADL2_Adapter_AdapterInfo_Get.argtypes = [ctypes.c_void_p,
                                                 ctypes.POINTER(AdapterInfo),
                                                 ctypes.c_int]
    dll.ADL2_New_QueryPMLogData_Get.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                                ctypes.POINTER(Metrics)]
    rc = dll.ADL2_Main_Control_Create(malloc_cb, 1, ctypes.byref(ctx))
    if rc != 0:
        print(f"ADL2_Main_Control_Create rc={rc}")
        return 1
    n = ctypes.c_int()
    if dll.ADL2_Adapter_NumberOfAdapters_Get(ctx, ctypes.byref(n)) != 0:
        print("NumberOfAdapters failed")
        return 1
    entries = (AdapterInfo * n.value)()
    for e in entries:
        e.size = ctypes.sizeof(AdapterInfo)
    dll.ADL2_Adapter_AdapterInfo_Get(ctx, entries, ctypes.sizeof(entries))
    for i, e in enumerate(entries):
        print(f"adapter {i}: bus={e.bus} dev={e.device} fn={e.function} "
              f"vendor=0x{e.vendor:04x} name={e.name.decode(errors='replace')}")
    for s in range(samples):
        for i in range(n.value):
            m = Metrics()
            m.size = ctypes.sizeof(Metrics)
            rc = dll.ADL2_New_QueryPMLogData_Get(ctx, i, ctypes.byref(m))
            if rc != 0:
                continue
            vals = []
            for idx, (name, unit) in SENSORS.items():
                item = m.sensors[idx]
                if item.supported and item.value >= 0:
                    vals.append(f"{name}={item.value}{unit}")
            if vals:
                print(f"t={s} adapter={i} " + " ".join(vals))
        if s + 1 < samples:
            time.sleep(interval)
    dll.ADL2_Main_Control_Destroy(ctx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
