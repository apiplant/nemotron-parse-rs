export type PreviewKind = "speech" | "document" | "emoji";
type Link = { label: string; href: string };
type Section = { id: string; title: string; text: string; code?: string; routes?: [string, string][]; links?: Link[] };
type Project = {
  name: string; kind: PreviewKind; headline: string; description: string;
  exampleTitle: string; exampleHeading: string; exampleDescription: string;
  downloads: Link[]; exampleCommand: string; serve: string; docsIntro: string;
  modelLabel: string; modelUrl: string;
  features: { title: string; text: string }[]; docs: Section[];
};

export const project: Project = {
  name: "nemotron-parse-rs", kind: "document",
  headline: "Turn PDFs and page images into structured text.",
  description: "Run NVIDIA Nemotron 3.5 Parse locally with Rust and Candle. Read Markdown, text blocks, and bounding boxes from images or full PDFs.",
  exampleTitle: "Two-page PDF",
  exampleHeading: "From PDF to Markdown",
  exampleDescription: "The Rust PDF renderer split this two-page input into images. Nemotron extracted text from both pages, including the rotated second page.",
  downloads: [{ label: "Download source PDF", href: "/media/example.pdf" }, { label: "Download JSON output", href: "/media/example.json" }],
  exampleCommand: "nemotron-parse-rs parse example.pdf > document.json",
  serve: "nemotron-parse-rs serve",
  docsIntro: "Install Nemotron Parse with a package manager, set up the model, and parse documents locally.",
  modelLabel: "NVIDIA model card", modelUrl: "https://huggingface.co/nvidia/Nemotron-3.5-Parse",
  features: [
    { title: "Full PDF or one page", text: "Rasterize PDFs in Rust, parse pages in order, or export each page as its own PNG." },
    { title: "Structured results", text: "Get Markdown and JSON blocks with classes, bounding boxes, and text." },
    { title: "Local inference", text: "Build for CPU or NVIDIA CUDA. One executable ships the CLI, browser tool, and HTTP API." },
  ],
  docs: [
    { id: "install", title: "Install with a package manager", text: "Install the CPU build with Homebrew, apt, or pacman. Add the signed ApiPlant repository once for apt or pacman. On Linux x86_64, apt and pacman also provide nemotron-parse-rs-cuda for systems with a compatible NVIDIA driver and CUDA runtime. Fetch the model after installation.",
      code: `# macOS Apple Silicon or Linux
brew tap apiplant/tap
brew install apiplant/tap/nemotron-parse-rs

# Debian or Ubuntu
curl -fsSL https://apt.apiplant.com/apiplant-archive-keyring.gpg | sudo tee /usr/share/keyrings/apiplant.gpg >/dev/null
echo 'deb [signed-by=/usr/share/keyrings/apiplant.gpg] https://apt.apiplant.com stable main' | sudo tee /etc/apt/sources.list.d/apiplant.list >/dev/null
sudo apt update
sudo apt install nemotron-parse-rs

# Arch Linux
curl -fsSL https://apiplant.github.io/pacman/apiplant.gpg -o /tmp/apiplant.gpg
keyid=$(gpg --show-keys --with-colons /tmp/apiplant.gpg | awk -F: '/^pub:/ {print $5; exit}')
sudo pacman-key --add /tmp/apiplant.gpg
sudo pacman-key --finger "$keyid" && sudo pacman-key --lsign-key "$keyid"
printf '\\n[apiplant]\\nSigLevel = Required DatabaseOptional\\nServer = https://apiplant.github.io/pacman/$arch\\n' | sudo tee -a /etc/pacman.conf >/dev/null
sudo pacman -Sy nemotron-parse-rs

# Download the model after installation
nemotron-parse-rs fetch` },
    { id: "source-build", title: "Build from source", text: "From the project checkout, build and embed the local SolidJS tool. Add --features cuda to the Cargo command for CUDA support.",
      code: "pnpm --dir studio install --frozen-lockfile\npnpm --dir studio build\n./scripts/embed-website.sh\ncargo build --release --locked" },
    { id: "models", title: "Model download", text: "Run fetch once if the weights are missing. It builds the BF16 Candle checkpoint in the local cache. Use --models-dir to select a different cache.",
      code: "nemotron-parse-rs fetch" },
    { id: "cli", title: "CLI and PDF", text: "Image inputs return a document. PDFs return a page count and an ordered array of page results. Page numbering starts at 1.",
      code: "nemotron-parse-rs parse page.png > page.json\nnemotron-parse-rs parse document.pdf > document.json\nnemotron-parse-rs parse document.pdf --page 2 > page-2.json\nnemotron-parse-rs render-pdf document.pdf pages/" },
    { id: "server", title: "Local tool and API", text: "Open http://127.0.0.1:8080 to preview and parse an image or PDF. Inference and PDF rendering run in the local Rust process.",
      code: `nemotron-parse-rs serve
curl --data-binary @document.pdf http://127.0.0.1:8080/parse -o document.json`,
      routes: [["POST /parse", "Parse an image or PDF. The optional max_new_tokens query parameter applies per page."], ["POST /render-pdf?page=2", "Render a PDF page to PNG and return X-Page-Count."], ["POST /prepare", "Inspect image preparation and patches."], ["POST /postprocess", "Decode raw model output."], ["GET /health", "Check model readiness."]] },
    { id: "license", title: "License", text: "The application scaffold is MIT licensed. The NVIDIA model architecture port and weights are subject to OpenMDW-1.1. The model card gives the full model terms." },
  ],
};
