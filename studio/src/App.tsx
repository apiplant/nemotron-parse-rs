import { Header } from "./Header";
import { For, Show, createSignal, onCleanup } from "solid-js";

type Prepared = {
  original_size: [number, number];
  content_size: [number, number];
  canvas_size: [number, number];
  patch_count: number;
};

type ParsedDocument = {
  markdown: string;
  blocks: unknown[];
  warnings: string[];
};

type ParsedPdf = { page_count: number; pages: { page: number; document: ParsedDocument }[] };

export function App() {
  const [file, setFile] = createSignal<File>();
  const [isPdf, setIsPdf] = createSignal(false);
  const [preview, setPreview] = createSignal("");
  const [previewImage, setPreviewImage] = createSignal<Blob>();
  const [page, setPage] = createSignal(1);
  const [pageCount, setPageCount] = createSignal(1);
  const [results, setResults] = createSignal<Record<number, ParsedDocument>>({});
  const [prepared, setPrepared] = createSignal<Prepared>();
  const [raw, setRaw] = createSignal("");
  const [decoded, setDecoded] = createSignal<ParsedDocument>();
  const [width, setWidth] = createSignal(1664);
  const [height, setHeight] = createSignal(2048);
  const [operation, setOperation] = createSignal("");
  const [error, setError] = createSignal("");
  const controller = new AbortController();

  onCleanup(() => {
    controller.abort();
    if (preview()) URL.revokeObjectURL(preview());
  });

  function showPreview(image?: Blob) {
    if (preview()) URL.revokeObjectURL(preview());
    setPreviewImage(image);
    setPreview(image ? URL.createObjectURL(image) : "");
  }

  async function request(path: string, body: BodyInit, type?: string) {
    const response = await fetch(path, {
      method: "POST",
      headers: type ? { "Content-Type": type } : undefined,
      body,
      signal: controller.signal,
    });
    if (response.ok) return response;

    if (response.headers.get("content-type")?.includes("application/json")) {
      const problem = await response.json() as { message?: string; error?: string };
      throw new Error(problem.message || problem.error || "Request failed.");
    }
    throw new Error((await response.text()) || "Request failed.");
  }

  async function run(message: string, action: () => Promise<void>) {
    if (operation()) return;
    setOperation(message);
    setError("");
    try {
      await action();
    } catch (problem) {
      if (!controller.signal.aborted) setError(problem instanceof Error ? problem.message : "Request failed.");
    } finally {
      setOperation("");
    }
  }

  async function showPdfPage(pdf: File, number: number) {
    const response = await request(`/render-pdf?page=${number}`, pdf);
    const count = Number(response.headers.get("X-Page-Count"));
    if (!Number.isSafeInteger(count) || count < number) throw new Error("Could not read the PDF page count.");
    const image = await response.blob();
    if (controller.signal.aborted) return;
    setPage(number);
    setPageCount(count);
    setPrepared(undefined);
    showPreview(image);
  }

  async function choose(next?: File) {
    setFile(next);
    setPage(1);
    setPageCount(1);
    setPrepared(undefined);
    setResults({});
    setError("");
    showPreview();
    const pdf = !!next && (next.type === "application/pdf" || next.name.toLowerCase().endsWith(".pdf"));
    setIsPdf(pdf);
    if (!next) return;
    if (pdf) await run("Opening PDF…", () => showPdfPage(next, 1));
    else showPreview(next);
  }

  async function changePage(number: number) {
    const pdf = file();
    if (pdf && number !== page()) await run("Rendering page…", () => showPdfPage(pdf, number));
  }

  async function prepare() {
    const image = previewImage();
    if (!image) return;
    await run("Preparing page…", async () => {
      setPrepared(await (await request("/prepare", image)).json() as Prepared);
    });
  }

  async function parsePage() {
    const image = previewImage();
    const number = page();
    if (!image) return;
    await run("Parsing page…", async () => {
      const document = await (await request("/parse", image)).json() as ParsedDocument;
      setResults((old) => ({ ...old, [number]: document }));
    });
  }

  async function parsePdf() {
    const pdf = file();
    if (!pdf) return;
    await run("Parsing PDF…", async () => {
      const document = await (await request("/parse", pdf)).json() as ParsedPdf;
      setResults(Object.fromEntries(document.pages.map(({ page, document }) => [page, document])));
    });
  }

  async function decode(event: SubmitEvent) {
    event.preventDefault();
    await run("Decoding…", async () => {
      const body = JSON.stringify({ raw_output: raw(), image_size: [width(), height()] });
      setDecoded(await (await request("/postprocess", body, "application/json")).json() as ParsedDocument);
    });
  }

  function downloadMarkdown() {
    const markdown = Object.entries(results())
      .sort(([left], [right]) => Number(left) - Number(right))
      .map(([number, document]) => isPdf() ? `## Page ${number}\n\n${document.markdown}` : document.markdown)
      .join("\n\n");
    const url = URL.createObjectURL(new Blob([markdown], { type: "text/markdown" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${file()?.name.replace(/\.[^.]+$/, "") || "document"}.md`;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return (
    <>
      <Header name="nemotron-parse" repository="nemotron-parse-rs" />
      <main>
        <section class="panel">
          <label for="document">Page image or PDF</label>
          <input id="document" type="file" accept="image/png,image/jpeg,image/webp,application/pdf,.pdf"
            disabled={!!operation()} onChange={(event) => void choose(event.currentTarget.files?.[0])} />
          <Show when={preview()}>
            <Show when={pageCount() > 1}>
              <div class="actions">
                <button class="secondary" disabled={page() === 1 || !!operation()} onClick={() => void changePage(page() - 1)}>Previous</button>
                <label>Page
                  <select value={page()} disabled={!!operation()} onChange={(event) => void changePage(Number(event.currentTarget.value))}>
                    <For each={Array.from({ length: pageCount() }, (_, index) => index + 1)}>
                      {(number) => <option value={number}>{number} / {pageCount()}</option>}
                    </For>
                  </select>
                </label>
                <button class="secondary" disabled={page() === pageCount() || !!operation()} onClick={() => void changePage(page() + 1)}>Next</button>
              </div>
            </Show>
            <img class="page-preview" src={preview()} alt={`Page ${page()} preview`} onLoad={(event) => {
              setWidth(event.currentTarget.naturalWidth);
              setHeight(event.currentTarget.naturalHeight);
            }} />
            <div class="actions">
              <button disabled={!!operation()} onClick={parsePage}>Parse page</button>
              <Show when={isPdf() && pageCount() > 1}>
                <button class="secondary" disabled={!!operation()} onClick={parsePdf}>Parse PDF</button>
              </Show>
              <button class="secondary" disabled={!!operation()} onClick={prepare}>Prepare page</button>
              <Show when={isPdf()}><a href={preview()} download={`page-${page()}.png`}>Download PNG</a></Show>
            </div>
          </Show>
          <Show when={operation()}><p role="status">{operation()}</p></Show>
          <Show when={error()}><p role="alert">{error()}</p></Show>
          <Show when={prepared()}>{(value) => (
            <p>{value().original_size.join(" × ")} px · {value().patch_count.toLocaleString()} patches</p>
          )}</Show>
        </section>

        <Show when={results()[page()]}>{(value) => <DocumentOutput document={value()} />}</Show>
        <Show when={Object.keys(results()).length}><p class="output"><button class="secondary" onClick={downloadMarkdown}>Download Markdown</button></p></Show>

        <details>
          <summary>Decode raw output</summary>
          <form class="decode-form" onSubmit={decode}>
            <div class="actions">
              <label>Width <input type="number" min="1" required value={width()} onInput={(event) => setWidth(Number(event.currentTarget.value))} /></label>
              <label>Height <input type="number" min="1" required value={height()} onInput={(event) => setHeight(Number(event.currentTarget.value))} /></label>
            </div>
            <label for="raw-output">Raw output</label>
            <textarea id="raw-output" value={raw()} onInput={(event) => setRaw(event.currentTarget.value)} rows="4" required />
            <button class="secondary" type="submit" disabled={!!operation() || !raw().trim()}>Decode</button>
          </form>
          <Show when={decoded()}>{(value) => <DocumentOutput document={value()} />}</Show>
        </details>
      </main>
    </>
  );
}

function DocumentOutput(props: { document: ParsedDocument }) {
  return (
    <div class="output">
      <h2>Markdown</h2>
      <pre>{props.document.markdown || "No text found."}</pre>
      <For each={props.document.warnings}>{(warning) => <p role="status">{warning}</p>}</For>
      <details><summary>Blocks ({props.document.blocks.length})</summary><pre>{JSON.stringify(props.document.blocks, null, 2)}</pre></details>
    </div>
  );
}
