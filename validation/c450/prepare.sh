#!/usr/bin/env bash
# Usage: bash prepare.sh /path/to/new/directory
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$1"
cd "$1"
for spec in NumericalEarth/Breeze:003ae96b53410a6b6ac6cf70247ee4413b67db0b CliMA/Oceananigans:42e4f9299b1b4ec630d78c3410aec37a1f406f1b CliMA/CubedSphere:abfdf1efadfa6bcf712128ae30c40071dd5f55a1; do
    project=${spec%:*}
    name=${project#*/}
    revision=${spec#*:}
    git init -q "$name"
    git -C "$name" fetch -q --depth=1 "https://github.com/$project.jl.git" "$revision"
    git -C "$name" checkout -q --detach FETCH_HEAD
    git -C "$name" apply "$here/inputs/$name.patch"
done
cp "$here/inputs/X.bin" CubedSphere/src/
sha256sum -c "$here/inputs/SHA256SUMS"
julia --startup-file=no --project=. -e '
    using Pkg
    Pkg.develop([Pkg.PackageSpec(path=abspath(name)) for name in ("CubedSphere", "Oceananigans", "Breeze")])
    Pkg.add(["StaticArrays", "JLD2"])
'
