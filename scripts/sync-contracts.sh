#!/usr/bin/env bash
# Re-vendor elcode-contracts at a given revision from a sibling checkout (see vendor/elcode-contracts/SOURCE.md).
set -euo pipefail
rev="${1:?usage: scripts/sync-contracts.sh <rev>}"
src="${CONTRACTS_REPO:-../elcode-contracts}"
dest="vendor/elcode-contracts"
git -C "$src" fetch -q origin
rm -rf "$dest/python" "$dest/schemas" "$dest/fixtures"
tmp="$(mktemp -d)"
git -C "$src" archive "$rev" generated/python schemas fixtures | tar -x -C "$tmp"
mv "$tmp/generated/python" "$dest/python"
mv "$tmp/schemas" "$tmp/fixtures" "$dest/"
rm -rf "$tmp"
sed -i -E "s/commit \`[0-9a-f]+\`/commit \`$(git -C "$src" rev-parse "$rev^{commit}")\`/" "$dest/SOURCE.md"
echo "vendored elcode-contracts at $rev"
