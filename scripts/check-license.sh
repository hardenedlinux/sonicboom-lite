#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Every source file carries GPL-2.0-or-later; nothing includes SonicBoom;
# third-party code is only what the whitelist names.
set -e
cd "$(dirname "$0")/.."
bad=0
for f in $(find include src tests tools scripts -type f \( -name '*.c' -o -name '*.h' -o -name '*.py' -o -name '*.sh' \)); do
  if ! head -3 "$f" | grep -q 'SPDX-License-Identifier: GPL-2.0-or-later'; then
    echo "missing SPDX header: $f"; bad=1
  fi
done
if grep -rnE '#include *[<"](sonicboom|boom)/' include src tests; then
  echo "sbl must not include SonicBoom headers"; bad=1
fi
for f in $(find third_party -type f); do
  case "$f" in
    third_party/monocypher/monocypher.c|third_party/monocypher/monocypher.h|\
    third_party/monocypher/monocypher-ed25519.c|third_party/monocypher/monocypher-ed25519.h|\
    third_party/monocypher/LICENCE.md|third_party/monocypher/UPSTREAM) ;;
    *) echo "third-party file not whitelisted: $f"; bad=1 ;;
  esac
done
[ $bad -eq 0 ] && echo "license: OK"
exit $bad
