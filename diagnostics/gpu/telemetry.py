"""Read hardware statistics in NVML device order and join CUDA ranks by UUID."""

from common.devices.nvidia import Memory, Q, Util, Violation, process_count, read, watts

FIELDS = [
    "sm_MHz",
    "vram_MHz",
    "temp_C",
    "power_W",
    "enforced_W",
    "pstate",
    "flags",
    "gpu_pct",
    "mem_busy_pct",
    "used_MiB",
    "processes",
    "power_violation_ns",
    "thermal_violation_ns",
]


def measure(lib, dev):
    util = read(lib, "UtilizationRates", dev, T=Util)
    mem = read(lib, "MemoryInfo", dev, T=Memory)
    flags = read(lib, "CurrentClocksEventReasons", dev, T=Q)
    if flags is None:
        flags = read(lib, "CurrentClocksThrottleReasons", dev, T=Q)
    pw = read(lib, "ViolationStatus", dev, 0, T=Violation)
    heat = read(lib, "ViolationStatus", dev, 1, T=Violation)
    return [
        read(lib, "ClockInfo", dev, 1),
        read(lib, "ClockInfo", dev, 2),
        read(lib, "Temperature", dev, 0),
        watts(read(lib, "PowerUsage", dev)),
        watts(read(lib, "EnforcedPowerLimit", dev)),
        read(lib, "PerformanceState", dev),
        flags,
        util.gpu if util else None,
        util.mem if util else None,
        round(mem.used / 2**20, 1) if mem else None,
        process_count(lib, dev),
        pw.violationtime if pw else None,
        heat.violationtime if heat else None,
    ]


def describe(lib, h):
    return {
        "limit_W": watts(read(lib, "PowerManagementLimit", h)),
        "enforced_W": watts(read(lib, "EnforcedPowerLimit", h)),
        "default_W": watts(read(lib, "PowerManagementDefaultLimit", h)),
        "max_sm_MHz": read(lib, "MaxClockInfo", h, 1),
        "slowdown_C": read(lib, "TemperatureThreshold", h, 1),
        "supported_mask": read(lib, "SupportedClocksThrottleReasons", h, T=Q),
        "before": measure(lib, h),
    }
