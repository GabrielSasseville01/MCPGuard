#!/usr/bin/env bash

# Install script for the spawn tool bundle
# This sets up the Python path for the spawn library

bundle_dir=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

# Add the lib directory to PYTHONPATH so spawn_agent can be imported
export PYTHONPATH="$bundle_dir/lib":$PYTHONPATH

echo "✅ Spawn tool bundle installed"
