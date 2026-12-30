"""Official measurements use the 24 GiB GeForce RTX 4090 hardware class."""

import csv
import functools
import io
import subprocess


def eligible(name, memory_mib):
    # NVML reports usable framebuffer, typically 24564 MiB on a 24 GiB card.
    return name == "NVIDIA GeForce RTX 4090" and 23 * 1024 <= memory_mib <= 24 * 1024


@functools.lru_cache(maxsize=1)
def inventory():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    devices = {}
    for index, uuid, name, mib in csv.reader(
        io.StringIO(output), skipinitialspace=True
    ):
        devices[int(index)] = dict(
            index=int(index),
            uuid=uuid,
            name=name,
            memory_MiB=int(mib),
            eligible=eligible(name, int(mib)),
        )
    return devices


def require_device(index):
    devices = inventory()
    if index not in devices or not devices[index]["eligible"]:
        allowed = [i for i, d in devices.items() if d["eligible"]]
        raise ValueError(
            f"GPU {index} is outside the 24 GiB RTX 4090 class. Eligible indices: {allowed}"
        )
    return devices[index]


def _cpulist(text):
    cpus = set()
    for value in text.strip().split(","):
        if value:
            ends = list(map(int, value.split("-")))
            cpus.update(range(ends[0], ends[-1] + 1))
    return cpus


@functools.lru_cache(maxsize=1)
def _gpu_cpu_nodes():
    from pathlib import Path

    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
        text=True,
    )
    nodes = {}
    for idx, address in csv.reader(io.StringIO(output), skipinitialspace=True):
        domain, rest = address.lower().split(":", 1)
        location = Path("/sys/bus/pci/devices") / f"{int(domain, 16):04x}:{rest}"
        nodes[int(idx)] = _cpulist((location / "local_cpulist").read_text())
    return nodes


def render_cpu_set(index, allowed):
    from pathlib import Path

    nodes = _gpu_cpu_nodes()
    peers = [
        i
        for i in sorted(nodes)
        if inventory()[i]["eligible"] and nodes[i] == nodes[index]
    ]
    local = nodes[index] & allowed
    if not local:
        raise ValueError("The render runner needs CPUs local to the assigned GPU")
    cores = sorted(
        {
            tuple(
                sorted(
                    _cpulist(
                        (
                            Path("/sys/devices/system/cpu")
                            / f"cpu{i}/topology/thread_siblings_list"
                        ).read_text()
                    )
                    & local
                )
            )
            for i in local
        }
    )
    groups = cores[peers.index(index) :: len(peers)] or cores
    return {cpu for group in groups for cpu in group}
