#!/usr/bin/env bash
#
# SPDX-FileCopyrightText: Copyright 2026 Fujitsu Limited
#
# SPDX-License-Identifier: Apache-2.0
#

# Clean and rebuild/reinstall the ginkgo_lib Python extension.
# Usage: GINKGO_DIR=/path/to/ginkgo ./rebuild.sh
set -euo pipefail
cd "$(dirname "$0")"

echo "Uninstalling ginkgo_lib..."
pip uninstall -y ginkgo_lib || true

echo "Cleaning build artifacts..."
rm -rf build/ dist/ ./*.egg-info ginkgo_lib_build/*.so ginkgo_lib_build/*.so.* ginkgo_lib_build/LICENSE.ginkgo

echo "Building wheel..."
pip wheel . --no-build-isolation --no-deps -w dist

echo "Installing..."
pip install --force-reinstall --no-deps dist/ginkgo_lib-*.whl

echo "Done."
