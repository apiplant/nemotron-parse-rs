export type InstallMethod = { label: string; platform: string; code: string };

export const installMethods: InstallMethod[] = [
  { label: "Homebrew", platform: "macOS Apple Silicon · Linux", code: "brew tap apiplant/tap\nbrew install apiplant/tap/nemotron-parse-rs" },
  { label: "Debian / Ubuntu", platform: "amd64 · arm64", code: "curl -fsSL https://apt.apiplant.com/apiplant-archive-keyring.gpg | sudo tee /usr/share/keyrings/apiplant.gpg >/dev/null\necho 'deb [signed-by=/usr/share/keyrings/apiplant.gpg] https://apt.apiplant.com stable main' | sudo tee /etc/apt/sources.list.d/apiplant.list >/dev/null\nsudo apt update\nsudo apt install nemotron-parse-rs" },
  { label: "Arch Linux", platform: "x86_64", code: "curl -fsSL https://apiplant.github.io/pacman/apiplant.gpg -o /tmp/apiplant.gpg\nkeyid=$(gpg --show-keys --with-colons /tmp/apiplant.gpg | awk -F: '/^pub:/ {print $5; exit}')\nsudo pacman-key --add /tmp/apiplant.gpg\nsudo pacman-key --finger \"$keyid\" && sudo pacman-key --lsign-key \"$keyid\"\nprintf '\\n[apiplant]\\nSigLevel = Required DatabaseOptional\\nServer = https://apiplant.github.io/pacman/$arch\\n' | sudo tee -a /etc/pacman.conf >/dev/null\nsudo pacman -Sy nemotron-parse-rs" },
];
