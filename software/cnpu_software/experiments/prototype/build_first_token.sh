#!/bin/bash
# Build a test-only ELF. Keep the logits that produced the first token before KV commit.
set -eu
cd "$(dirname "$0")/../.."
base=$(realpath ../../build/cnpu_software)
dest=$base/first-token
mkdir -p "$dest/serve"
cp -r "$base/validation/fixed/serve/online" "$dest/serve/"
cp -r online/rocket "$dest/"
python3 - "$dest/rocket/serve_llama.c" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
s = p.read_text()
needle = '        error = prepare_window(&token, 1, 1);'
assert s.count(needle) == 1
s = s.replace('static uint16_t logits[128256];', 'static uint16_t logits[128256], first_scores[128256];')
s = s.replace(needle, '''        if (turn.produced == 1)
            memcpy(first_scores, logits, sizeof(logits));
''' + needle)
s = s.replace('reply_bytes, logits, logits_bytes', 'reply_bytes, first_scores, logits_bytes')
p.write_text(s)
PY
make serve-elf BUILD_DIR="$dest" ONLINE_ROCKET="$dest/rocket" TARGET_JSON="$base/target.json" -o "$base/target.json"
