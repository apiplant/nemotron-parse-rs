export function Header() {
  return (
    <header class="topbar">
      <a class="brand" href="/" aria-label="Nemotron Parse Rust home"><span class="brand-mark">N</span><span>nemotron<span class="brand-rs">-parse-rs</span></span></a>
      <nav aria-label="Main navigation"><a href="#playground-title">Playground</a><a href="#postprocess-title">Output tools</a><a href="https://github.com/apiplant/nemotron-parse-rs" target="_blank" rel="noreferrer">GitHub ↗</a></nav>
      <span class="build-status"><i /> Native Rust tools</span>
    </header>
  );
}
