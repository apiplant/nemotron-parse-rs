use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use nemotron_parse_rs::{
    default_models_dir,
    download::ensure_model_files,
    model::{self, CandleNemotron},
    parser, pdf, prepare_page, prepare_page_on_device, prepare_rgb_page_on_device,
};
use ntex::web;
use serde::{Deserialize, Serialize};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex, mpsc},
};

fn default_device() -> &'static str {
    if cfg!(feature = "cuda") { "auto" } else { "cpu" }
}

#[derive(Parser)]
#[command(
    name = "nemotron-parse-rs",
    version,
    about = "Rust document parsing tools for NVIDIA Nemotron 3.5 Parse"
)]
struct Args {
    /// Select CPU or CUDA. CUDA builds use CUDA when available and otherwise fall back to CPU.
    #[arg(long, global = true, env = "NEMOTRON_DEVICE", default_value_t = default_device().to_string())]
    device: String,
    #[arg(long, global = true, env = "NEMOTRON_MODELS_DIR", default_value_os_t = default_models_dir())]
    models_dir: PathBuf,
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Parse an image or all pages of a PDF.
    Parse {
        input: PathBuf,
        /// Parse only this one-based page of a PDF.
        #[arg(long)]
        page: Option<usize>,
        #[arg(long, default_value_t = 4096)]
        max_new_tokens: usize,
    },
    /// Write each PDF page to a numbered PNG file.
    RenderPdf { input: PathBuf, output_dir: PathBuf },
    /// Apply the native image processor and write normalized 16x16 patch floats.
    Prepare {
        input: PathBuf,
        /// Optional output path for little-endian f32 patch data.
        #[arg(long)]
        patches: Option<PathBuf>,
    },
    /// Decode a model's raw coordinate/class tokens into blocks and Markdown.
    Postprocess {
        input: PathBuf,
        output: PathBuf,
        #[arg(long)]
        width: u32,
        #[arg(long)]
        height: u32,
        #[arg(long, value_enum, default_value_t = OutputFormat::Json)]
        format: OutputFormat,
    },
    /// Download the public checkpoint and atomically create a Candle-ready BF16 copy.
    Fetch,
    /// Serve the SolidJS companion UI and local preprocessing/postprocessing API.
    Serve {
        #[arg(long, env = "NEMOTRON_ADDR", default_value = "127.0.0.1:8080")]
        addr: String,
        #[arg(long, env = "NEMOTRON_QUEUE_SIZE", default_value_t = 1)]
        queue_size: usize,
        #[arg(long, env = "NEMOTRON_MAX_UPLOAD_MIB", default_value_t = 50)]
        max_upload_mib: usize,
    },
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum OutputFormat {
    Json,
    Markdown,
}

#[derive(Serialize)]
struct PreparedSummary {
    original_size: [u32; 2],
    content_size: [u32; 2],
    canvas_size: [u32; 2],
    patch_grid: [u32; 2],
    patch_count: usize,
    patch_file: Option<String>,
}

#[derive(Deserialize)]
struct PostprocessRequest {
    raw_output: String,
    image_size: [u32; 2],
}

#[derive(Default, Deserialize)]
struct ParseQuery {
    max_new_tokens: Option<usize>,
}

#[derive(Deserialize)]
struct PdfPreviewQuery {
    #[serde(default = "first_page")]
    page: usize,
}

fn first_page() -> usize {
    1
}

#[derive(Serialize)]
struct ParsedPdfPage {
    page: usize,
    document: parser::Document,
}

struct PrepareJob {
    bytes: Vec<u8>,
    device: String,
    reply: futures_channel::oneshot::Sender<Result<serde_json::Value>>,
}

struct ParseJob {
    bytes: Vec<u8>,
    max_new_tokens: usize,
    reply: futures_channel::oneshot::Sender<Result<serde_json::Value>>,
}

#[ntex::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    match args.command {
        Action::Parse {
            input,
            page,
            max_new_tokens,
        } => {
            let bytes =
                std::fs::read(&input).with_context(|| format!("reading {}", input.display()))?;
            let engine =
                CandleNemotron::from_dir(&args.models_dir, model::model_device(&args.device)?)?;
            let document = parse_input(&engine, bytes, page, max_new_tokens)?;
            println!("{}", serde_json::to_string_pretty(&document)?);
        }
        Action::RenderPdf { input, output_dir } => {
            use std::io::Write;

            let bytes =
                std::fs::read(&input).with_context(|| format!("reading {}", input.display()))?;
            let pdf = pdf::PdfDocument::open(bytes)?;
            std::fs::create_dir_all(&output_dir)?;
            let rasterizer = pdf.rasterizer();
            for page in 1..=pdf.page_count() {
                let png = rasterizer.png(page)?;
                let path = output_dir.join(format!("page-{page:04}.png"));
                std::fs::File::create_new(&path)
                    .with_context(|| format!("creating {}", path.display()))?
                    .write_all(&png)
                    .with_context(|| format!("writing {}", path.display()))?;
            }
        }
        Action::Prepare { input, patches } => {
            let bytes =
                std::fs::read(&input).with_context(|| format!("reading {}", input.display()))?;
            let page = prepare_page(&bytes, &args.device)?;
            if let Some(path) = &patches {
                let mut file = std::fs::File::create(path)
                    .with_context(|| format!("creating {}", path.display()))?;
                use std::io::Write;
                for value in &page.patches {
                    file.write_all(&value.to_le_bytes())?;
                }
                file.sync_all()?;
            }
            let summary = PreparedSummary {
                original_size: page.original_size,
                content_size: page.content_size,
                canvas_size: page.canvas_size,
                patch_grid: page.patch_grid,
                patch_count: page.patch_count(),
                patch_file: patches.map(|path| path.display().to_string()),
            };
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
        Action::Postprocess {
            input,
            output,
            width,
            height,
            format,
        } => {
            if width == 0 || height == 0 {
                bail!("image width and height must be nonzero");
            }
            let raw = std::fs::read_to_string(&input)
                .with_context(|| format!("reading {}", input.display()))?;
            let document = parser::parse_raw(&raw, [width, height]);
            let bytes = match format {
                OutputFormat::Json => serde_json::to_vec_pretty(&document)?,
                OutputFormat::Markdown => {
                    if document.markdown.is_empty() {
                        raw.into_bytes()
                    } else {
                        document.markdown.into_bytes()
                    }
                }
            };
            std::fs::write(&output, bytes)
                .with_context(|| format!("writing {}", output.display()))?;
        }
        Action::Fetch => {
            ensure_model_files(&args.models_dir)?;
            eprintln!(
                "Nemotron checkpoint and BF16 Candle cache ready in {}",
                args.models_dir.display()
            );
        }
        Action::Serve {
            addr,
            queue_size,
            max_upload_mib,
        } => {
            serve(
                addr,
                queue_size,
                max_upload_mib,
                args.device,
                args.models_dir,
            )
            .await?;
        }
    }
    Ok(())
}

fn parse_input(
    engine: &CandleNemotron,
    bytes: Vec<u8>,
    selected_page: Option<usize>,
    max_new_tokens: usize,
) -> Result<serde_json::Value> {
    if !pdf::is_pdf(&bytes) {
        if selected_page.is_some() {
            bail!("--page requires a PDF input");
        }
        let page = prepare_page_on_device(&bytes, engine.device())?;
        let document = engine.parse_prepared_page_on_device(&page, max_new_tokens)?;
        return Ok(serde_json::to_value(document)?);
    }
    let pdf = pdf::PdfDocument::open(bytes)?;
    let page_count = pdf.page_count();
    let rasterizer = pdf.rasterizer();
    let range = selected_page.map_or(1..=page_count, |page| page..=page);
    let pages = range
        .map(|page| {
            let result = || -> Result<_> {
                let rgb = rasterizer.rgb(page)?;
                let prepared = prepare_rgb_page_on_device(rgb, engine.device())?;
                let document = engine.parse_prepared_page_on_device(&prepared, max_new_tokens)?;
                Ok(ParsedPdfPage { page, document })
            };
            result().with_context(|| format!("processing PDF page {page}"))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(serde_json::json!({ "page_count": page_count, "pages": pages }))
}

async fn serve(
    addr: String,
    queue_size: usize,
    max_upload_mib: usize,
    device: String,
    models_dir: PathBuf,
) -> Result<()> {
    if queue_size == 0 {
        bail!("--queue-size must be greater than zero");
    }
    if max_upload_mib == 0 {
        bail!("--max-upload-mib must be greater than zero");
    }
    let max_upload_bytes = max_upload_mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| anyhow::anyhow!("--max-upload-mib is too large"))?;
    let model_cache_display = models_dir.display().to_string();
    let (worker_tx, worker_rx) = mpsc::sync_channel::<PrepareJob>(queue_size);
    std::thread::Builder::new()
        .name("nemotron-preprocess".into())
        .spawn(move || {
            for job in worker_rx {
                let result = prepare_page(&job.bytes, &job.device).and_then(|page| {
                    serde_json::to_value(PreparedSummary {
                        original_size: page.original_size,
                        content_size: page.content_size,
                        canvas_size: page.canvas_size,
                        patch_grid: page.patch_grid,
                        patch_count: page.patch_count(),
                        patch_file: None,
                    })
                    .map_err(Into::into)
                });
                let _ = job.reply.send(result);
            }
        })?;
    let (parse_tx, parse_rx) = mpsc::sync_channel::<ParseJob>(queue_size);
    let model_status = Arc::new(Mutex::new("loading".to_owned()));
    let worker_status = model_status.clone();
    let worker_device = device.clone();
    std::thread::Builder::new()
        .name("nemotron-inference".into())
        .spawn(move || {
            let engine = model::model_device(&worker_device)
                .and_then(|device| CandleNemotron::from_dir(&models_dir, device));
            if let Ok(mut status) = worker_status.lock() {
                *status = match &engine {
                    Ok(_) => "ready".to_owned(),
                    Err(error) => format!("unavailable: {error}"),
                };
            }
            for job in parse_rx {
                let result = engine
                    .as_ref()
                    .map_err(|error| anyhow::anyhow!(error.to_string()))
                    .and_then(|engine| parse_input(engine, job.bytes, None, job.max_new_tokens));
                let _ = job.reply.send(result);
            }
        })?;
    let tx_prepare = worker_tx.clone();
    let tx_parse = parse_tx.clone();
    let health_status = model_status.clone();
    let server_device = device.clone();
    let server = web::HttpServer::new(async move |_| {
        let prepare_worker = tx_prepare.clone();
        let request_device = server_device.clone();
        let parse_worker = tx_parse.clone();
        let health_status = health_status.clone();
        web::App::new()
            .service(web::resource("/").route(web::get().to(index)))
            .service(web::resource("/assets/app.js").route(web::get().to(app_js)))
            .service(web::resource("/assets/app.css").route(web::get().to(app_css)))
            .service(web::resource("/mark.svg").route(web::get().to(mark)))
            .service(web::resource("/render-pdf").route(web::post().to(
                move |body: web::types::Payload, query: web::types::Query<PdfPreviewQuery>| {
                    render_pdf_preview(body, query.into_inner().page, max_upload_bytes)
                },
            )))
            .service(
                web::resource("/health")
                    .route(web::get().to(move || health(health_status.clone()))),
            )
            .service(web::resource("/parse").route(web::post().to(
                move |body: web::types::Payload, query: web::types::Query<ParseQuery>| {
                    parse(
                        body,
                        query.into_inner(),
                        parse_worker.clone(),
                        max_upload_bytes,
                    )
                },
            )))
            .service(web::resource("/prepare").route(web::post().to(
                move |body: web::types::Payload| {
                    prepare(
                        body,
                        prepare_worker.clone(),
                        max_upload_bytes,
                        request_device.clone(),
                    )
                },
            )))
            .service(
                web::resource("/postprocess").route(
                    web::post()
                        .to(move |body: web::types::Payload| postprocess(body, max_upload_bytes)),
                ),
            )
    })
    .bind(&addr, ntex::SharedCfg::default())?;
    eprintln!("nemotron-parse-rs UI: http://{addr}/");
    eprintln!("API: POST /parse, /prepare, and /postprocess");
    eprintln!("Candle inference worker loading model cache from {model_cache_display}");
    server.run().await?;
    Ok(())
}

async fn index() -> web::HttpResponse {
    web::HttpResponse::Ok()
        .content_type("text/html; charset=utf-8")
        .body(include_str!("../ui/web/index.html"))
}

async fn app_js() -> web::HttpResponse {
    web::HttpResponse::Ok()
        .content_type("text/javascript; charset=utf-8")
        .body(include_bytes!("../ui/web/assets/app.js").as_slice())
}

async fn app_css() -> web::HttpResponse {
    web::HttpResponse::Ok()
        .content_type("text/css; charset=utf-8")
        .body(include_bytes!("../ui/web/assets/app.css").as_slice())
}

async fn mark() -> web::HttpResponse {
    web::HttpResponse::Ok()
        .content_type("image/svg+xml")
        .body(include_str!("../ui/web/mark.svg"))
}

async fn health(status: Arc<Mutex<String>>) -> web::HttpResponse {
    let inference = status
        .lock()
        .map(|value| value.clone())
        .unwrap_or_else(|_| "status unavailable".to_owned());
    web::HttpResponse::Ok().json(&serde_json::json!({
        "status": "ready",
        "preprocessing": "ready",
        "native_inference": inference
    }))
}

async fn prepare(
    mut body: web::types::Payload,
    worker: mpsc::SyncSender<PrepareJob>,
    max_upload: usize,
    device: String,
) -> web::HttpResponse {
    let bytes = match collect_body(&mut body, max_upload).await {
        Ok(bytes) => bytes,
        Err(response) => return response,
    };
    run_prepare(bytes, worker, device).await
}

async fn render_pdf_preview(
    mut body: web::types::Payload,
    page: usize,
    max_upload: usize,
) -> web::HttpResponse {
    let bytes = match collect_body(&mut body, max_upload).await {
        Ok(bytes) => bytes,
        Err(response) => return response,
    };
    match ntex::rt::spawn_blocking(move || -> Result<_> {
        let pdf = pdf::PdfDocument::open(bytes)?;
        Ok((pdf.page_count(), pdf.rasterizer().png(page)?))
    })
    .await
    {
        Ok(Ok((pages, png))) => {
            let mut response = web::HttpResponse::Ok();
            response.set_header("X-Page-Count", pages.to_string());
            response.content_type("image/png").body(png)
        }
        Ok(Err(error)) => web::HttpResponse::BadRequest().body(error.to_string()),
        Err(_) => web::HttpResponse::InternalServerError().body("PDF rendering failed"),
    }
}

async fn parse(
    mut body: web::types::Payload,
    query: ParseQuery,
    worker: mpsc::SyncSender<ParseJob>,
    max_upload: usize,
) -> web::HttpResponse {
    let bytes = match collect_body(&mut body, max_upload).await {
        Ok(bytes) => bytes,
        Err(response) => return response,
    };
    run_parse(bytes, query.max_new_tokens.unwrap_or(4096), worker).await
}

async fn run_parse(
    bytes: Vec<u8>,
    max_new_tokens: usize,
    worker: mpsc::SyncSender<ParseJob>,
) -> web::HttpResponse {
    let (tx, rx) = futures_channel::oneshot::channel();
    if worker
        .try_send(ParseJob {
            bytes,
            max_new_tokens,
            reply: tx,
        })
        .is_err()
    {
        let mut response = web::HttpResponse::ServiceUnavailable();
        response.set_header("Retry-After", "2");
        return response.body("native inference queue is full or unavailable; check GET /health");
    }
    match rx.await {
        Ok(Ok(value)) => web::HttpResponse::Ok().json(&value),
        Ok(Err(error)) => web::HttpResponse::ServiceUnavailable().json(&serde_json::json!({
            "error": "native_inference_unavailable",
            "message": error.to_string()
        })),
        Err(_) => web::HttpResponse::InternalServerError().body("native inference worker failed"),
    }
}

async fn postprocess(mut body: web::types::Payload, max_upload: usize) -> web::HttpResponse {
    let bytes = match collect_body(&mut body, max_upload).await {
        Ok(bytes) => bytes,
        Err(response) => return response,
    };
    let request: PostprocessRequest = match serde_json::from_slice(&bytes) {
        Ok(request) => request,
        Err(error) => return web::HttpResponse::BadRequest().body(error.to_string()),
    };
    if request.image_size[0] == 0 || request.image_size[1] == 0 {
        return web::HttpResponse::BadRequest().body("image_size width and height must be nonzero");
    }
    web::HttpResponse::Ok().json(&parser::parse_raw(&request.raw_output, request.image_size))
}

async fn run_prepare(
    bytes: Vec<u8>,
    worker: mpsc::SyncSender<PrepareJob>,
    device: String,
) -> web::HttpResponse {
    let (tx, rx) = futures_channel::oneshot::channel();
    if worker
        .try_send(PrepareJob {
            bytes,
            device,
            reply: tx,
        })
        .is_err()
    {
        let mut response = web::HttpResponse::ServiceUnavailable();
        response.set_header("Retry-After", "2");
        return response.body("preprocessing queue is full; retry shortly");
    }
    match rx.await {
        Ok(Ok(value)) => web::HttpResponse::Ok().json(&value),
        Ok(Err(error)) => web::HttpResponse::BadRequest().body(error.to_string()),
        Err(_) => web::HttpResponse::InternalServerError().body("preprocessing worker failed"),
    }
}

async fn collect_body(
    body: &mut web::types::Payload,
    max_upload: usize,
) -> std::result::Result<Vec<u8>, web::HttpResponse> {
    let mut bytes = Vec::new();
    while let Some(chunk) = body.recv().await {
        match chunk {
            Ok(chunk) => bytes.extend_from_slice(&chunk),
            Err(_) => return Err(web::HttpResponse::BadRequest().body("invalid request body")),
        }
        if bytes.len() > max_upload {
            return Err(
                web::HttpResponse::PayloadTooLarge().body("upload exceeds --max-upload-mib")
            );
        }
    }
    Ok(bytes)
}
