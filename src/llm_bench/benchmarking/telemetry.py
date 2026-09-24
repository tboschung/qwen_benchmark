"""Portable, best-effort host telemetry."""

from __future__ import annotations

import os
import platform
import resource
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _read(path: str | Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None


def system_snapshot() -> dict[str, Any]:
    try:
        load = list(os.getloadavg())
    except OSError:
        load = []
    result: dict[str, Any] = {"timestamp": datetime.now(UTC).isoformat(),
                              "monotonic_ns": time.monotonic_ns(), "load_average": load}
    meminfo = _read("/proc/meminfo")
    if meminfo:
        wanted = {"MemTotal", "MemFree", "MemAvailable", "Buffers", "Cached", "SwapTotal", "SwapFree"}
        result["memory_kib"] = {key: int(value.split()[0]) for key, value in
                                (line.split(":", 1) for line in meminfo.splitlines()) if key in wanted}
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    result["child_resource_usage"] = {"user_cpu_seconds": usage.ru_utime,
        "system_cpu_seconds": usage.ru_stime, "max_rss_kib": usage.ru_maxrss}
    temperatures = {}
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        value = _read(zone / "temp")
        if value and value.lstrip("-").isdigit():
            temperatures[_read(zone / "type") or zone.name] = int(value) / 1000
    if temperatures:
        result["temperatures_c"] = temperatures
    frequencies = {}
    for cpu in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*")):
        value = _read(cpu / "cpufreq/scaling_cur_freq")
        if value and value.isdigit():
            frequencies[cpu.name] = int(value)
    if frequencies:
        result["cpu_frequency_khz"] = frequencies
    return result


def system_info() -> dict[str, Any]:
    uname = platform.uname()
    return {"platform": platform.platform(), "python": sys.version.split()[0], "backend": "ollama",
            "hostname": uname.node, "machine": uname.machine, "processor": uname.processor,
            "logical_cpu_count": os.cpu_count(), "kernel": uname.release,
            "initial_snapshot": system_snapshot()}
