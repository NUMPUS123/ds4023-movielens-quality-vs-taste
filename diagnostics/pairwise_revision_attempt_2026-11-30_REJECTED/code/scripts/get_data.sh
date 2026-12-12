#!/usr/bin/env bash
# Downloads MovieLens ml-latest-small (~1 MB) from GroupLens into data/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
curl -fL -o data/ml-latest-small.zip https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
python3 -c "import zipfile; zipfile.ZipFile('data/ml-latest-small.zip').extractall('data')"
ls data/ml-latest-small
