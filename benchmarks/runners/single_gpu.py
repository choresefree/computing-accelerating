"""Run independent compute and memory benchmarks on each assigned GPU."""

import os

from benchmarks.availability.device import select_device
from benchmarks.reporting import log


def main():
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch

    from benchmarks.performance.compute import MATRIX_N
    from benchmarks.performance.compute.matmul import buffers, measure_matmul
    from benchmarks.performance.memory.bandwidth import memory_bandwidth_gbs
    from common.devices.cuda import configure_matmul

    gpu = int(os.getenv("LOCAL_RANK", "0"))
    select_device(gpu, int(os.getenv("LOCAL_WORLD_SIZE", "1")))
    configure_matmul()
    props = torch.cuda.get_device_properties(gpu)
    free_bytes, _ = torch.cuda.mem_get_info()
    fp32 = measure_matmul(buffers(torch.float32))["tflops"]
    bf16 = None
    if torch.cuda.is_bf16_supported():
        bf16 = round(measure_matmul(buffers(torch.bfloat16))["tflops"], 2)
    log(
        "single_gpu",
        gpu=gpu,
        model=props.name,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        total_GiB=round(props.total_memory / 2**30, 2),
        free_GiB_before=round(free_bytes / 2**30, 2),
        matrix_n=MATRIX_N,
        fp32_TFLOPS=round(fp32, 2),
        bf16_dense_TFLOPS=bf16,
        vram_copy_read_write_GB_s=round(memory_bandwidth_gbs(), 2),
    )


if __name__ == "__main__":
    main()
