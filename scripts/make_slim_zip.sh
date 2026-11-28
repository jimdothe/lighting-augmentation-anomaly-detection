#!/usr/bin/env bash
# Run on your laptop (not Colab). Builds <category>_slim.zip with only the
# labelled splits (train, validation, test_public), dropping the unlabeled
# test_private* folders (~3.4 GB for rice). Optional: the Colab setup cell
# already skips test_private* when unzipping the full rice.zip.
#
# Usage: bash scripts/make_slim_zip.sh "/path/to/folder/that/contains/rice" rice
set -euo pipefail
SRC_DIR="${1:-.}"
CAT="${2:-rice}"
cd "$SRC_DIR"
for d in train validation test_public; do
  [ -d "$CAT/$d" ] || { echo "missing $SRC_DIR/$CAT/$d"; exit 1; }
done
# -0 = store only: PNGs are already compressed, so this is much faster.
zip -r -0 -q "${CAT}_slim.zip" "$CAT/train" "$CAT/validation" "$CAT/test_public" -x '*.DS_Store'
ls -lh "${CAT}_slim.zip"
