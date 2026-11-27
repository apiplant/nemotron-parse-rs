# nemotron-parse-rs local browser tool

pnpm install --frozen-lockfile && pnpm build builds the interface embedded by the Rust executable. Run `../scripts/embed-website.sh` after building to copy the bundle into `ui/web`. For local development, run pnpm dev and start the Rust server at 127.0.0.1:8080.

The public project site is in ../website.
