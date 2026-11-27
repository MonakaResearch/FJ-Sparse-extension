<!--
SPDX-FileCopyrightText: Copyright 2026 Fujitsu Limited

SPDX-License-Identifier: Apache-2.0
-->

# Ginkgo source

Clone and build Ginkgo in this directory. `setup.py` expects it at
`ginkgo_repo/ginkgo` unless `GINKGO_DIR` is set. The FBCSR SVE kernel used by this
project is in the `fbcsr_fp32_sve` branch of
[MonakaResearch/ginkgo](https://github.com/MonakaResearch/ginkgo):

```bash
git clone https://github.com/MonakaResearch/ginkgo.git
cd ginkgo
git checkout fbcsr_fp32_sve
```

See [Step 1 of the top-level README](../README.md#step-1-ginkgo-setup-and-build-prerequisite)
for the CMake configuration and build commands. This directory's contents (apart from
this file) are ignored by git.
