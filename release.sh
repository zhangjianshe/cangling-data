#!/usr/bin/env bash
# Bump the patch version, commit, tag, and push. GitHub Actions compiles amd64+arm64 and pushes Harbor images.
set -euo pipefail

root="$(cd "$(dirname "$0")" && pwd)"
cd "$root"

if [[ ! -f Cargo.toml ]]; then
  echo "run this script from the cangling-data repository" >&2
  exit 1
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo "working tree is dirty; commit or stash first" >&2
  git status --short
  exit 1
fi

echo "running release preflight checks"
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --release --locked --bin cangling-data

current="$(sed -n 's/^version = "\([0-9][0-9]*\.[0-9][0-9]*\.[0-9][0-9]*\)"/\1/p' Cargo.toml | head -n1)"
if [[ -z "$current" ]]; then
  echo "could not read version from Cargo.toml" >&2
  exit 1
fi

IFS=. read -r major minor patch <<<"$current"
new="${major}.${minor}.$((patch + 1))"

if git rev-parse -q --verify "refs/tags/v${new}" >/dev/null; then
  echo "tag v${new} already exists" >&2
  exit 1
fi

sed -i "s/^version = \"${current}\"/version = \"${new}\"/" Cargo.toml
python3 - "$current" "$new" <<'PY'
from pathlib import Path
import sys
current, new = sys.argv[1], sys.argv[2]
lock = Path("Cargo.lock")
old = f'name = "cangling-data"\nversion = "{current}"'
updated = f'name = "cangling-data"\nversion = "{new}"'
text = lock.read_text()
if old not in text:
    raise SystemExit(f"Cargo.lock is missing {old!r}")
lock.write_text(text.replace(old, updated, 1))
PY

# Verify the manually synchronized Cargo.lock before creating release history.
cargo check --locked

git add Cargo.toml Cargo.lock
# Do not put [skip ci] here: GitHub would also skip the tag push that must compile and publish.
git commit -m "Release v${new}"
git tag -a "v${new}" -m "Release v${new}"

remote="${1:-origin}"
branch="$(git rev-parse --abbrev-ref HEAD)"
git push "$remote" "HEAD:refs/heads/${branch}"
git push "$remote" "v${new}"

echo "released v${current} -> v${new} and pushed ${branch} to ${remote}"
echo "CI will build (linux/amd64 + linux/arm64) and push:"
echo "  harbor.cangling.cn:22002/cangling/cangling-data:${new}"
echo "  harbor.cangling.cn:22002/cangling/cangling-data:latest"
