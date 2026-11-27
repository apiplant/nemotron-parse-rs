#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
website_dir="$repo_root/studio/dist"
embed_dir="$repo_root/ui/web"
for expected in index.html mark.svg assets/app.js assets/app.css; do
  if [[ ! -f "$website_dir/$expected" ]]; then
    printf 'missing website build asset: %s\n' "$website_dir/$expected" >&2
    exit 1
  fi
done
mkdir -p "$embed_dir/assets"
cp "$website_dir/index.html" "$embed_dir/index.html"
cp "$website_dir/mark.svg" "$embed_dir/mark.svg"
cp "$website_dir/assets/app.js" "$embed_dir/assets/app.js"
cp "$website_dir/assets/app.css" "$embed_dir/assets/app.css"
printf 'Embedded SolidJS UI in %s\n' "$embed_dir"
