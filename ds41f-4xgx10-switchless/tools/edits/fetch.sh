#!/usr/bin/env bash
# Fetch the published refusal-edit files (docs/refusal-edits.md) from Hugging Face into tools/edits/data/, where the
# recipe, the tests and the tools look for them. The repository and revision are pinned in data/HF_SOURCE; every file
# is checked against data/SHA256SUMS, and a file already there with the right hash is left alone.
#   fetch.sh [NAME...]      (default: every file in data/SHA256SUMS)
#   EDITS_HF_REPO / EDITS_HF_REVISION override the pin; HF_TOKEN, if set, is sent (the repository is public).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data="$here/data"
read -r pin_repo pin_rev < "$data/HF_SOURCE"
repo="${EDITS_HF_REPO:-$pin_repo}"
rev="${EDITS_HF_REVISION:-$pin_rev}"

want_sha() { awk -v n="$1" '$2 == n { print $1 }' "$data/SHA256SUMS"; }
sha_of() { sha256sum "$1" 2>/dev/null | awk '{print $1}'; }

names=("$@")
[[ ${#names[@]} -gt 0 ]] || mapfile -t names < <(awk '{print $2}' "$data/SHA256SUMS")
auth=()
[[ -z "${HF_TOKEN:-}" ]] || auth=(-H "Authorization: Bearer $HF_TOKEN")

rc=0
for name in "${names[@]}"; do
  sha=$(want_sha "$name")
  if [[ -z "$sha" ]]; then
    echo "fetch.sh: $name is not a published edit file (not in data/SHA256SUMS)" >&2
    rc=1
    continue
  fi
  dst="$data/$name"
  [[ "$(sha_of "$dst")" == "$sha" ]] && continue
  url="https://huggingface.co/$repo/resolve/$rev/$name"
  echo "fetch.sh: $name from $repo @ ${rev:0:8}" >&2
  if ! curl -fsSL --retry 3 "${auth[@]}" -o "$dst.tmp" "$url"; then
    rm -f "$dst.tmp"
    echo "fetch.sh: could not download $url" >&2
    rc=1
    continue
  fi
  got=$(sha_of "$dst.tmp")
  if [[ "$got" != "$sha" ]]; then
    rm -f "$dst.tmp"
    echo "fetch.sh: $name has sha256 $got, data/SHA256SUMS says $sha" >&2
    rc=1
    continue
  fi
  mv -f "$dst.tmp" "$dst"
done
exit $rc
