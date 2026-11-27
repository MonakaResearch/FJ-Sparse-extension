#
# SPDX-FileCopyrightText: Copyright 2026 Fujitsu Limited
#
# SPDX-License-Identifier: Apache-2.0
#

"""
Build script for the ``ginkgo_lib`` PyTorch C++ extension.

``ginkgo_lib`` wraps a Ginkgo FBCSR (fixed-block CSR) sparse matrix and exposes
it to Python as ``ginkgo_lib.GinkgoLinearOp`` via pybind11.

Target: Arm Neoverse V1 (e.g. AWS Graviton3), CPU execution via OpenMP.

Ginkgo location
---------------
Set ``GINKGO_DIR`` to the root of a built Ginkgo source tree (the directory that
contains ``include/`` and ``build/``). Defaults to ``./ginkgo_repo/ginkgo``.

    GINKGO_DIR=/path/to/ginkgo pip install . --no-build-isolation
"""

import os
import shutil
import subprocess
import sys

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE_DIR = "ginkgo_lib_build"
GINKGO_LIBS = ["libginkgo", "libginkgo_omp"]

# ----------------------------------------------------------------------
# Ginkgo paths
# ----------------------------------------------------------------------
ginkgo_base = os.path.abspath(
    os.environ.get("GINKGO_DIR", os.path.join(HERE, "ginkgo_repo", "ginkgo"))
)
ginkgo_lib_dir = os.path.join(ginkgo_base, "build", "lib")

torch_lib_path = os.path.join(os.path.dirname(torch.__file__), "lib")


# ----------------------------------------------------------------------
# MPI include paths
# ----------------------------------------------------------------------
# If Ginkgo was configured with MPI support, its public headers include
# <mpi.h>, so the MPI include directories are needed even though this
# extension does not use MPI directly.
def mpi_include_dirs():
    try:
        args = subprocess.check_output(
            ["mpicxx", "--showme:compile"], stderr=subprocess.DEVNULL
        ).decode().split()
        return [a[2:] for a in args if a.startswith("-I")]
    except (OSError, subprocess.CalledProcessError):
        fallback = "/usr/lib/aarch64-linux-gnu/openmpi/include"
        return [fallback] if os.path.isdir(fallback) else []


# ----------------------------------------------------------------------
# Bundle Ginkgo shared libraries into the package
# ----------------------------------------------------------------------
def find_patchelf():
    exe = shutil.which("patchelf") or shutil.which(
        "patchelf", path=os.path.dirname(sys.executable)
    )
    if exe is None:
        raise RuntimeError(
            "patchelf is required to bundle the Ginkgo libraries "
            "(pip install patchelf)."
        )
    return exe


def ginkgo_lib_closure(patchelf):
    """Return the real paths of libginkgo/libginkgo_omp and every libginkgo*
    library they depend on, directly or transitively (e.g. libginkgo_reference,
    libginkgo_device and the stub libraries of disabled backends)."""
    pending, found = [], {}
    for libname in GINKGO_LIBS:
        link_path = os.path.join(ginkgo_lib_dir, f"{libname}.so")
        if not os.path.exists(link_path):
            raise FileNotFoundError(
                f"{link_path} not found. Build Ginkgo first and/or set "
                f"GINKGO_DIR (currently: {ginkgo_base})."
            )
        pending.append(os.path.realpath(link_path))
    while pending:
        path = pending.pop()
        name = os.path.basename(path)
        if name in found:
            continue
        found[name] = path
        needed = subprocess.check_output([patchelf, "--print-needed", path]).decode().split()
        for dep in needed:
            if dep.startswith("libginkgo") and dep not in found:
                dep_path = os.path.join(ginkgo_lib_dir, dep)
                if not os.path.exists(dep_path):
                    raise FileNotFoundError(f"{dep} (needed by {name}) not found in {ginkgo_lib_dir}")
                pending.append(dep_path)
    return sorted(found.values())


def copy_ginkgo_libs(dest_dir):
    """Copy the Ginkgo shared libraries next to the extension and set their
    RPATH to $ORIGIN, so the package is self-contained: it neither depends on
    nor embeds the path of the Ginkgo build directory."""
    os.makedirs(dest_dir, exist_ok=True)
    patchelf = find_patchelf()
    for path in ginkgo_lib_closure(patchelf):
        dest = os.path.join(dest_dir, os.path.basename(path))
        shutil.copy(path, dest)
        subprocess.check_call([patchelf, "--set-rpath", "$ORIGIN", dest])
    # Ginkgo is BSD-3-Clause: ship its license with the bundled binaries.
    ginkgo_license = os.path.join(ginkgo_base, "LICENSE")
    if os.path.exists(ginkgo_license):
        shutil.copy(ginkgo_license, os.path.join(dest_dir, "LICENSE.ginkgo"))


class GinkgoBuildExt(BuildExtension):
    def run(self):
        super().run()
        # Place the libraries next to the built extension: in build_lib for
        # wheels/installs, and in the source package dir for --inplace builds.
        copy_ginkgo_libs(os.path.join(self.build_lib, "ginkgo_lib"))
        if self.inplace:
            copy_ginkgo_libs(PACKAGE_DIR)


ext_modules = [
    CppExtension(
        name="ginkgo_lib.ginkgo_lib",
        sources=["ginkgo_linear.cpp"],
        include_dirs=[
            os.path.join(ginkgo_base, "include"),
            os.path.join(ginkgo_base, "build", "include"),
            os.path.join(ginkgo_base, "core"),
            *mpi_include_dirs(),
        ],
        library_dirs=[ginkgo_lib_dir],
        libraries=["ginkgo", "ginkgo_omp"],
        extra_compile_args=[
            "-O3",
            "-mcpu=neoverse-v1",
            "-fopenmp",
            "-funroll-loops",
            "-std=c++17",
        ],
        extra_link_args=[
            "-fopenmp",
            # Find the bundled Ginkgo libraries next to the extension.
            "-Wl,-rpath,$ORIGIN",
            # Find libtorch/libc10 at runtime.
            f"-Wl,-rpath,{torch_lib_path}",
        ],
    )
]

setup(
    name="ginkgo_lib",
    version="0.1.0",
    description="PyTorch block-sparse (FBCSR) linear operator backed by Ginkgo, "
    "optimized for Arm SVE",
    license="Apache-2.0",
    python_requires=">=3.9",
    package_dir={"ginkgo_lib": PACKAGE_DIR},
    packages=["ginkgo_lib"],
    ext_modules=ext_modules,
    cmdclass={"build_ext": GinkgoBuildExt},
)
