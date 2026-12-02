# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in native HIP SiTU for BF16 vectors."""

import functools
import hashlib
import importlib.util
import json
import os
import subprocess
import sysconfig
from pathlib import Path

import torch
from filelock import FileLock


def enabled(x):
    backend = os.environ.get("RAON_ROCM_SITU_BACKEND", "legacy")
    if backend not in ("legacy", "hip_vector"):
        raise ValueError(f"Unknown standalone Raon SiTU backend: {backend}")
    # Dispatch only the supported first-layer FFN decode shapes.
    return (
        backend == "hip_vector"
        and x.shape[-1] == 24064
        and 0 < x.numel() // x.shape[-1] <= 32
    )


@functools.cache
def load():
    if not torch.version.hip:
        raise RuntimeError("Native SiTU requires ROCm")
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        raise RuntimeError("Experimental native SiTU requires gfx950")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Compile native SiTU before graph capture")
    from torch.utils.cpp_extension import include_paths, library_paths

    source = Path(__file__).with_name("rocm_situ.hip")
    identity = hashlib.sha256(
        source.read_bytes() + torch.__version__.encode()
    ).hexdigest()[:20]
    root = Path(os.environ.get("RAON_SITU_HIP_BUILD_DIR", "/tmp/raon-situ-hip"))
    root = root / identity
    root.mkdir(parents=True, exist_ok=True)
    name = "raon_situ_" + identity
    binary = root / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    with FileLock(str(root / "build.lock")):
        if not binary.exists():
            import shutil

            hipcc = shutil.which("hipcc")
            if hipcc is None:
                raise RuntimeError("Native SiTU requires hipcc on PATH")
            libs = library_paths(device_type="cuda")
            command = [
                hipcc,
                "-x",
                "hip",
                "--offload-arch=gfx950",
                "-std=c++20",
                "-O3",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                f"-DTORCH_EXTENSION_NAME={name}",
                f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
                "-I" + sysconfig.get_path("include"),
            ]
            command += ["-I" + p for p in include_paths(device_type="cuda")]
            temporary = binary.with_suffix(".building.so")
            command += [str(source), "-o", str(temporary)]
            for p in libs:
                command += ["-L" + p, "-Wl,-rpath," + p]
            command += [
                "-ltorch_python",
                "-ltorch",
                "-ltorch_cpu",
                "-ltorch_hip",
                "-lc10",
                "-lc10_hip",
                "-lamdhip64",
            ]
            (root / "build-command.json").write_text(json.dumps(command, indent=2))
            with (root / "build.log").open("w") as log:
                subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, check=True
                )
            temporary.replace(binary)
    spec = importlib.util.spec_from_file_location(name, binary)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load native SiTU module at {binary}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def forward(x, beta, linear_beta):
    module = load()
    out = torch.empty((*x.shape[:-1], x.shape[-1] // 2), device=x.device, dtype=x.dtype)
    module.forward(
        x, out, float(beta), -1.0 if linear_beta is None else float(linear_beta)
    )
    return out
