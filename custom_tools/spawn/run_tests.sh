#!/usr/bin/env bash
#
# Run tests for the spawn tool
#

set -e

# Get the directory of this script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

echo "🧪 Running spawn tool tests..."
echo ""

# Check if pytest is installed
if ! command -v pytest &> /dev/null; then
    echo "❌ pytest is not installed. Please install it with:"
    echo "   pip install pytest"
    exit 1
fi

# Run the tests
cd "$SCRIPT_DIR/tests"
pytest "$@"

echo ""
echo "✅ Tests complete!"

