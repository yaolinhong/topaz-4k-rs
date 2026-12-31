use std::collections::BTreeMap;
use std::io::SeekFrom;
use std::net::UdpSocket;
use std::path::{Component, Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll};

use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::{Bytes, BytesMut};
use futures_util::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::fs::File;
use tokio::io::{AsyncRead, AsyncSeekExt, AsyncWriteExt, BufWriter, ReadBuf};

use crate::command::{
    build_giga_direct_args, build_photo_direct_args, build_video_direct_args,
    format_command_display, parse_extra_args,
};
use crate::discover::{
    KernelInfo, RuntimeProfile, WorkspaceDirs, clean_path, detect_runtime_profile, discover_kernels,
};
use crate::engine::{KernelPool, SubmitRequest};
use crate::probe::{is_image_path, is_video_path, probe_media};

const MAX_UPLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024; // 2 GB streaming upload limit
const STREAM_CHUNK_SIZE: usize = 64 * 1024;
const INDEX_HTML: &str = include_str!("web_ui.html");

pub struct AppState {
    pub dirs: WorkspaceDirs,
    pub pool: Arc<KernelPool>,
    pub kernels: RwLock<BTreeMap<String, KernelInfo>>,
    pub profile: RuntimeProfile,
    pub default_proxy: String,
}

impl AppState {
    pub fn new(
        dirs: WorkspaceDirs,
        max_workers: usize,
        shards_override: Option<usize>,
        default_proxy: String,
    ) -> Arc<Self> {
        let profile = detect_runtime_profile(shards_override);
        let kernels = discover_kernels(&dirs);
        let pool = Arc::new(KernelPool::new(dirs.clone(), profile.clone(), max_workers));
        Arc::new(Self {
            dirs,
            pool,
            kernels: RwLock::new(kernels),
            profile,
            default_proxy,
        })
    }

    pub fn kernels_snapshot(&self, refresh: bool) -> BTreeMap<String, KernelInfo> {
        if refresh {
            let fresh = discover_kernels(&self.dirs);
            let mut w = self.kernels.write().unwrap();
            *w = fresh.clone();
            return fresh;
        }
        self.kernels.read().unwrap().clone()
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(index_handler))
        .route("/index.html", get(index_handler))
        .route("/healthz", get(healthz_handler))
        .route("/api/info", get(info_handler))
        .route("/api/jobs", get(list_jobs_handler))
        .route("/api/jobs/{job_id}", get(get_job_handler))
        .route("/api/jobs/{job_id}/cancel", post(cancel_job_handler))
        .route("/api/preview", post(preview_handler))
        .route("/api/run", post(run_handler))
        .route("/api/upload", post(upload_handler))
        .route("/api/media", get(media_handler))
        .with_state(state)
}

async fn index_handler() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn healthz_handler() -> Json<Value> {
    Json(json!({ "ok": true, "engine": "topaz-4k-rs", "version": env!("CARGO_PKG_VERSION") }))
}

#[derive(Deserialize, Default)]
struct InfoQuery {
    refresh: Option<String>,
}

#[derive(Serialize)]
struct SampleEntry {
    name: String,
    path: String,
    #[serde(rename = "type")]
    kind: &'static str,
}

fn list_samples(dirs: &WorkspaceDirs) -> Vec<SampleEntry> {
    let Ok(rd) = std::fs::read_dir(&dirs.testdata) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        let kind = if is_video_path(&p) {
            "video"
        } else if is_image_path(&p) {
            "image"
        } else {
            continue;
        };
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        let rel = p
            .strip_prefix(&dirs.root)
            .unwrap_or(&p)
            .to_string_lossy()
            .replace('\\', "/");
        entries.push(SampleEntry {
            name,
            path: rel,
            kind,
        });
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    entries
}

async fn info_handler(
    State(state): State<Arc<AppState>>,
    Query(q): Query<InfoQuery>,
) -> Json<Value> {
    let refresh = matches!(q.refresh.as_deref(), Some("1" | "true"));
    let kernels = state.kernels_snapshot(refresh);
    let cpu_count = state.pool.cpu_count();
    let samples = list_samples(&state.dirs);
    Json(json!({
        "ok": true,
        "engine": "topaz-4k-rs",
        "version": env!("CARGO_PKG_VERSION"),
        "platform": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "in_colab": state.profile.in_colab,
        "in_docker": state.profile.in_docker,
        "gpus": state.profile.gpus,
        "profile_label": state.profile.profile_label,
        "cpu_count": cpu_count,
        "recommended_concurrency": (cpu_count / 2).clamp(2, 16),
        "recommended_shards": state.profile.recommended_shards,
        "max_concurrency": 64,
        "kernels": kernels,
        "default_kernel": "video",
        "default_video_codec": state.profile.default_codec,
        "default_video_device": state.profile.default_device,
        "samples": samples,
        "default_proxy": state.default_proxy,
    }))
}

async fn list_jobs_handler(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "ok": true,
        "jobs": state.pool.list_jobs()
    }))
}

async fn get_job_handler(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    match state.pool.get_job(job_id.trim()) {
        Some(snap) => (StatusCode::OK, Json(json!(snap))).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "任务不存在" })),
        )
            .into_response(),
    }
}

async fn cancel_job_handler(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    let id = job_id.trim();
    let ok = state.pool.cancel_job(id);
    let code = if ok {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    };
    (code, Json(json!({ "ok": ok, "job_id": id }))).into_response()
}

fn collect_raw_inputs(payload: &Map<String, Value>) -> Vec<String> {
    if let Some(arr) = payload.get("inputs").and_then(Value::as_array) {
        let items: Vec<String> = arr
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        if !items.is_empty() {
            return items;
        }
    }
    if let Some(single) = payload.get("input_path").and_then(Value::as_str) {
        return single
            .split(['\r', '\n', ','])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
    }
    Vec::new()
}

fn resolve_input_path(dirs: &WorkspaceDirs, raw: &str) -> PathBuf {
    let p = PathBuf::from(raw);
    if !p.is_absolute() {
        let cand = dirs.root.join(&p);
        if cand.exists() {
            return clean_path(std::fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    clean_path(std::fs::canonicalize(&p).unwrap_or(p))
}

fn expand_inputs(
    dirs: &WorkspaceDirs,
    raw_inputs: &[String],
    product: &str,
    recursive: bool,
) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for raw in raw_inputs {
        let resolved = resolve_input_path(dirs, raw);
        if resolved.is_file() {
            if seen.insert(resolved.clone()) {
                files.push(resolved);
            }
        } else if resolved.is_dir() {
            collect_dir_files(&resolved, product, recursive, &mut seen, &mut files);
        }
    }
    files
}

fn collect_dir_files(
    dir: &Path,
    product: &str,
    recursive: bool,
    seen: &mut std::collections::HashSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.is_file() {
            let valid = if product == "video" {
                is_video_path(&p)
            } else {
                is_image_path(&p)
            };
            if valid && seen.insert(p.clone()) {
                out.push(p);
            }
        } else if recursive && p.is_dir() {
            collect_dir_files(&p, product, true, seen, out);
        }
    }
}

fn parse_shards_field(payload: &Map<String, Value>) -> Option<usize> {
    let val = payload
        .get("shards")
        .or_else(|| payload.get("params").and_then(|p| p.get("shards")))?;
    match val {
        Value::Number(n) => n.as_u64().map(|v| v as usize),
        Value::String(s) => {
            let t = s.trim();
            if t.eq_ignore_ascii_case("auto") || t.is_empty() {
                None
            } else {
                t.parse::<usize>().ok()
            }
        }
        _ => None,
    }
}

async fn preview_handler(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<Value>,
) -> Response {
    let Some(obj) = payload.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "Invalid JSON object" })),
        )
            .into_response();
    };
    match build_preview(&state, obj) {
        Ok(v) => (StatusCode::OK, Json(v)).into_response(),
        Err((code, v)) => (code, Json(v)).into_response(),
    }
}

fn build_preview(state: &AppState, obj: &Map<String, Value>) -> Result<Value, (StatusCode, Value)> {
    let product = obj
        .get("product")
        .and_then(Value::as_str)
        .unwrap_or("video")
        .to_ascii_lowercase();
    let kernels = state.kernels_snapshot(false);
    let Some(kernel) = kernels.get(&product).cloned() else {
        return Err((
            StatusCode::BAD_REQUEST,
            json!({ "ok": false, "error": format!("不支持的桌面端内核: {product}") }),
        ));
    };

    let raw_inputs = collect_raw_inputs(obj);
    if raw_inputs.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            json!({ "ok": false, "error": "请至少选择一个文件或输入目录路径" }),
        ));
    }
    let recursive = obj
        .get("recursive")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let files = expand_inputs(&state.dirs, &raw_inputs, &product, recursive);
    if files.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            json!({ "ok": false, "error": format!("未找到任何存在的输入文件: {:?}", raw_inputs) }),
        ));
    }

    let params = obj
        .get("params")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let extra_args = parse_extra_args(obj.get("extra_args"));
    let placeholder = PathBuf::from(
        kernel
            .executable_path
            .as_deref()
            .or_else(|| kernel.search_paths.first().map(String::as_str))
            .unwrap_or("ffmpeg"),
    );

    let args = if product == "video" {
        let stem = files[0]
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("video");
        let sample_target = state.dirs.outputs.join(format!("{stem}_video_out.mp4"));
        let info = probe_media(&files[0], kernel.ffprobe_path.as_deref().map(Path::new));
        build_video_direct_args(
            &files[0],
            &sample_target,
            &info,
            &params,
            &extra_args,
            state.profile.default_device,
            &state.profile.default_codec,
        )
    } else if product == "photo" {
        build_photo_direct_args(&[files[0].clone()], &state.dirs.outputs, &params, &extra_args)
    } else {
        build_giga_direct_args(&files[0], &state.dirs.outputs, &params, &extra_args)
    };

    let concurrency = obj
        .get("concurrency")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(1, 64))
        .unwrap_or_else(|| state.pool.cpu_count());
    let batch_size = obj
        .get("batch_size")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).max(1))
        .unwrap_or(1);
    let effective_batch = if matches!(product.as_str(), "video" | "giga") {
        1
    } else {
        batch_size
    };
    let task_count = files.len().div_ceil(effective_batch);
    let mut full_cmd = Vec::with_capacity(args.len() + 1);
    full_cmd.push(placeholder.to_string_lossy().into_owned());
    full_cmd.extend(args.iter().cloned());

    Ok(json!({
        "ok": true,
        "product": product,
        "product_name": kernel.product_name,
        "installed": kernel.installed,
        "executable_path": kernel.executable_path,
        "file_count": files.len(),
        "task_count": task_count,
        "effective_concurrency": concurrency.min(task_count),
        "effective_batch_size": effective_batch,
        "shards": parse_shards_field(obj).unwrap_or_else(|| state.pool.default_shards()),
        "command": full_cmd,
        "command_str": format_command_display(&placeholder, &args),
    }))
}

async fn run_handler(State(state): State<Arc<AppState>>, Json(payload): Json<Value>) -> Response {
    let Some(obj) = payload.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "Invalid JSON object" })),
        )
            .into_response();
    };
    if let Err((code, v)) = build_preview(&state, obj) {
        return (code, Json(v)).into_response();
    }

    let product = obj
        .get("product")
        .and_then(Value::as_str)
        .unwrap_or("video")
        .to_ascii_lowercase();
    let kernels = state.kernels_snapshot(false);
    let Some(kernel) = kernels.get(&product).cloned() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": format!("不支持的桌面端内核: {product}") })),
        )
            .into_response();
    };

    if !kernel.installed || kernel.executable_path.is_none() {
        let searched = kernel.search_paths.join("、");
        return (
            StatusCode::PRECONDITION_FAILED,
            Json(json!({
                "ok": false,
                "installed": false,
                "error": format!("本机未安装 {} 原生桌面端（不兜底）。已探测路径：{}", kernel.product_name, searched),
            })),
        )
            .into_response();
    }

    let raw_inputs = collect_raw_inputs(obj);
    let recursive = obj
        .get("recursive")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let files = expand_inputs(&state.dirs, &raw_inputs, &product, recursive);
    let params = obj
        .get("params")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let extra_args = parse_extra_args(obj.get("extra_args"));
    let concurrency = obj
        .get("concurrency")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(1, 64))
        .unwrap_or_else(|| state.pool.cpu_count());
    let batch_size = obj
        .get("batch_size")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).max(1))
        .unwrap_or(1);
    let shards = parse_shards_field(obj);
    let proxy = obj
        .get("proxy")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    let snap = state.pool.submit(SubmitRequest {
        product,
        kernel,
        input_files: files,
        output_override: None,
        params,
        extra_args,
        concurrency,
        shards,
        batch_size,
        proxy,
    });

    (StatusCode::OK, Json(json!(snap))).into_response()
}

#[derive(Deserialize, Default)]
struct UploadQuery {
    filename: Option<String>,
}

fn safe_filename(raw: &str) -> String {
    let base = Path::new(raw)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("upload.mp4");
    let p = Path::new(base);
    let raw_ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
    let clean_ext: String = raw_ext
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(10)
        .collect();
    let ext = if clean_ext.is_empty() {
        ".mp4".to_string()
    } else {
        format!(".{clean_ext}")
    };
    let raw_stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("video");
    let mut stem = String::with_capacity(raw_stem.len());
    let mut prev_us = false;
    for ch in raw_stem.chars() {
        if matches!(ch, '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || ch.is_whitespace()
        {
            if !prev_us {
                stem.push('_');
                prev_us = true;
            }
        } else {
            stem.push(ch);
            prev_us = false;
        }
    }
    let stem = stem.trim_matches(|c| c == '.' || c == '_');
    let stem = if stem.is_empty() { "video" } else { stem };
    format!("{stem}{ext}")
}

/// True streaming upload: constant ~64 KB RAM usage even for multi-hundred-MB 4K videos.
async fn upload_handler(
    State(state): State<Arc<AppState>>,
    Query(q): Query<UploadQuery>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    if let Some(cl) = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        && (cl == 0 || cl > MAX_UPLOAD_BYTES)
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "无效的文件大小（上限 2GB）" })),
        )
            .into_response();
    }

    if let Err(e) = tokio::fs::create_dir_all(&state.dirs.uploads).await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": format!("创建上传目录失败: {e}") })),
        )
            .into_response();
    }

    let filename = safe_filename(q.filename.as_deref().unwrap_or("upload.mp4"));
    let dest = state.dirs.uploads.join(&filename);
    let tmp = state
        .dirs
        .uploads
        .join(format!(".tmp_{filename}_{}", std::process::id()));

    let file = match File::create(&tmp).await {
        Ok(f) => f,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": format!("创建上传文件失败: {e}") })),
            )
                .into_response();
        }
    };

    let mut writer = BufWriter::with_capacity(STREAM_CHUNK_SIZE, file);
    let mut stream = body.into_data_stream();
    let mut written: u64 = 0;

    while let Some(chunk_res) = stream.next().await {
        match chunk_res {
            Ok(chunk) => {
                written = written.saturating_add(chunk.len() as u64);
                if written > MAX_UPLOAD_BYTES {
                    let _ = tokio::fs::remove_file(&tmp).await;
                    return (
                        StatusCode::PAYLOAD_TOO_LARGE,
                        Json(json!({ "ok": false, "error": "文件超过 2GB 上限" })),
                    )
                        .into_response();
                }
                if let Err(e) = writer.write_all(&chunk).await {
                    let _ = tokio::fs::remove_file(&tmp).await;
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({ "ok": false, "error": format!("写入失败: {e}") })),
                    )
                        .into_response();
                }
            }
            Err(e) => {
                let _ = tokio::fs::remove_file(&tmp).await;
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "ok": false, "error": format!("读取上传流失败: {e}") })),
                )
                    .into_response();
            }
        }
    }

    if written == 0 {
        let _ = tokio::fs::remove_file(&tmp).await;
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "上传内容为空" })),
        )
            .into_response();
    }

    if let Err(e) = writer.flush().await {
        let _ = tokio::fs::remove_file(&tmp).await;
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": format!("落盘失败: {e}") })),
        )
            .into_response();
    }
    drop(writer);

    let _ = tokio::fs::remove_file(&dest).await;
    if let Err(e) = tokio::fs::rename(&tmp, &dest).await {
        let _ = tokio::fs::remove_file(&tmp).await;
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": format!("提交上传文件失败: {e}") })),
        )
            .into_response();
    }

    let rel = dest
        .strip_prefix(&state.dirs.root)
        .unwrap_or(&dest)
        .to_string_lossy()
        .replace('\\', "/");
    let kind = if is_video_path(&dest) { "video" } else { "image" };
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "path": rel,
            "size": written,
            "type": kind,
        })),
    )
        .into_response()
}

#[derive(Deserialize, Default)]
struct MediaQuery {
    path: Option<String>,
    download: Option<String>,
}

fn is_under_allowed_roots(dirs: &WorkspaceDirs, candidate: &Path) -> bool {
    let Ok(canon) = std::fs::canonicalize(candidate) else {
        return false;
    };
    for root in [&dirs.testdata, &dirs.uploads, &dirs.outputs] {
        if let Ok(canon_root) = std::fs::canonicalize(root)
            && canon.starts_with(&canon_root)
        {
            return true;
        }
    }
    false
}

fn guess_mime(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("mp4" | "m4v") => "video/mp4",
        Some("mov") => "video/quicktime",
        Some("mkv") => "video/x-matroska",
        Some("webm") => "video/webm",
        Some("avi") => "video/x-msvideo",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("png") => "image/png",
        Some("webp") => "image/webp",
        Some("tif" | "tiff") => "image/tiff",
        _ => "application/octet-stream",
    }
}

fn parse_range_header(raw: &str, file_len: u64) -> Option<(u64, u64)> {
    let spec = raw.trim().strip_prefix("bytes=")?;
    let first = spec.split(',').next()?.trim();
    let (start_s, end_s) = first.split_once('-')?;
    if file_len == 0 {
        return None;
    }
    if start_s.is_empty() {
        let suffix: u64 = end_s.parse().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = file_len.saturating_sub(suffix);
        Some((start, file_len - 1))
    } else {
        let start: u64 = start_s.parse().ok()?;
        if start >= file_len {
            return None;
        }
        let end = if end_s.is_empty() {
            file_len - 1
        } else {
            end_s.parse::<u64>().ok()?.min(file_len - 1)
        };
        if start <= end {
            Some((start, end))
        } else {
            None
        }
    }
}

struct FileRangeStream {
    file: File,
    remaining: u64,
    buf: BytesMut,
}

impl FileRangeStream {
    fn new(file: File, remaining: u64) -> Self {
        Self {
            file,
            remaining,
            buf: BytesMut::with_capacity(STREAM_CHUNK_SIZE),
        }
    }
}

impl Stream for FileRangeStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.as_mut().get_mut();
        if this.remaining == 0 {
            return Poll::Ready(None);
        }
        let to_read = (this.remaining as usize).min(STREAM_CHUNK_SIZE);
        this.buf.clear();
        this.buf.reserve(to_read);
        let spare = this.buf.spare_capacity_mut();
        let mut read_buf = ReadBuf::uninit(&mut spare[..to_read]);
        match Pin::new(&mut this.file).poll_read(cx, &mut read_buf) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Err(e)) => Poll::Ready(Some(Err(e))),
            Poll::Ready(Ok(())) => {
                let n = read_buf.filled().len();
                if n == 0 {
                    this.remaining = 0;
                    return Poll::Ready(None);
                }
                // SAFETY: `poll_read` initialized the first `n` bytes of `spare`.
                unsafe { this.buf.set_len(n) };
                this.remaining = this.remaining.saturating_sub(n as u64);
                Poll::Ready(Some(Ok(this.buf.split().freeze())))
            }
        }
    }
}

async fn media_handler(
    State(state): State<Arc<AppState>>,
    Query(q): Query<MediaQuery>,
    headers: HeaderMap,
) -> Response {
    let raw = q.path.as_deref().unwrap_or("").trim();
    if raw.is_empty() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "Media path missing" })),
        )
            .into_response();
    }

    if Path::new(raw)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "ok": false, "error": "Invalid media path" })),
        )
            .into_response();
    }

    let target = resolve_input_path(&state.dirs, raw);
    if !target.is_file() || !is_under_allowed_roots(&state.dirs, &target) {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "Media file not found or not allowed" })),
        )
            .into_response();
    }

    let Ok(meta) = tokio::fs::metadata(&target).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let file_len = meta.len();
    let Ok(mut file) = File::open(&target).await else {
        return StatusCode::NOT_FOUND.into_response();
    };

    let mime = guess_mime(&target);
    let download = q.download.as_deref() == Some("1");
    let filename = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("video.mp4");

    if let Some(range_val) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) {
        let Some((start, end)) = parse_range_header(range_val, file_len) else {
            let mut resp = StatusCode::RANGE_NOT_SATISFIABLE.into_response();
            if let Ok(v) = HeaderValue::from_str(&format!("bytes */{file_len}")) {
                resp.headers_mut().insert(header::CONTENT_RANGE, v);
            }
            return resp;
        };
        if file.seek(SeekFrom::Start(start)).await.is_err() {
            return StatusCode::INTERNAL_SERVER_ERROR.into_response();
        }
        let chunk_len = end - start + 1;
        let stream = FileRangeStream::new(file, chunk_len);
        let mut resp = Response::builder()
            .status(StatusCode::PARTIAL_CONTENT)
            .header(header::CONTENT_TYPE, mime)
            .header(header::ACCEPT_RANGES, "bytes")
            .header(header::CONTENT_LENGTH, chunk_len.to_string())
            .header(
                header::CONTENT_RANGE,
                format!("bytes {start}-{end}/{file_len}"),
            );
        if download {
            resp = resp.header(
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{filename}\""),
            );
        }
        return resp
            .body(Body::from_stream(stream))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    let stream = FileRangeStream::new(file, file_len);
    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, mime)
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::CONTENT_LENGTH, file_len.to_string());
    if download {
        resp = resp.header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{filename}\""),
        );
    }
    resp.body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

pub fn detect_lan_ip() -> String {
    UdpSocket::bind("0.0.0.0:0")
        .and_then(|s| {
            s.connect("8.8.8.8:80")?;
            s.local_addr()
        })
        .map(|a| a.ip().to_string())
        .unwrap_or_else(|_| "127.0.0.1".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_parsing_cases() {
        assert_eq!(parse_range_header("bytes=0-99", 1000), Some((0, 99)));
        assert_eq!(parse_range_header("bytes=500-", 1000), Some((500, 999)));
        assert_eq!(parse_range_header("bytes=-100", 1000), Some((900, 999)));
        assert_eq!(parse_range_header("bytes=1000-1200", 1000), None);
        assert_eq!(parse_range_header("bytes=0-5000", 1000), Some((0, 999)));
    }

    #[test]
    fn safe_filename_preserves_chinese_and_blocks_separators() {
        assert_eq!(safe_filename("../分镜01 呆猫进场.mp4"), "分镜01_呆猫进场.mp4");
        assert_eq!(safe_filename("a/b:c?.mov"), "b_c.mov");
    }
}
