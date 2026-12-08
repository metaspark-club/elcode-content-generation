#!/usr/bin/env bash
# Re-vendor elcode-contracts at a given revision from a sibling checkout (see vendor/elcode-contracts/SOURCE.md).
set -euo pipefail
rev="${1:?usage: scripts/sync-contracts.sh <rev>}"
src="${CONTRACTS_REPO:-../elcode-contracts}"
dest="vendor/elcode-contracts"
git -C "$src" fetch -q origin
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
git -C "$src" archive "$rev" generated/python schemas fixtures templates | tar -x -C "$tmp"
rm -rf "$dest/python" "$dest/schemas" "$dest/fixtures" "$dest/templates"
mv "$tmp/generated/python" "$dest/python"
mv "$tmp/schemas" "$tmp/fixtures" "$tmp/templates" "$dest/"
commit="$(git -C "$src" rev-parse "$rev^{commit}")"
sed -i -E "s/commit \`[0-9a-f]+\`/commit \`$commit\`/" "$dest/SOURCE.md"
if [[ "$rev" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  sed -i -E "s/\(tag \`v[0-9.]+\`\)/(tag \`$rev\`)/; s/@v[0-9.]+#/@$rev#/" "$dest/SOURCE.md"
fi
echo "vendored elcode-contracts at $rev"
