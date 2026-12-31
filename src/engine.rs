use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{Map, Value};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Semaphore;

use crate::command::{
    build_giga_direct_args, build_photo_direct_args, build_video_concat_args,
    build_video_direct_args, build_video_shard_args, format_command_display, plan_video_shards,
};
use crate::discover::{KernelInfo, RuntimeProfile, WorkspaceDirs};
use crate::probe::{MediaInfo, probe_keyframes, probe_media};

static JOB_SEQ: AtomicU64 = AtomicU64::new(1);

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn gen_job_id() -> String {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let seq = JOB_SEQ.fetch_add(1, Ordering::Relaxed);
    format!(
        "{:08x}{:04x}",
        (ts & 0xFFFF_FFFF) as u32,
        (seq & 0xFFFF) as u16
    )
}

fn url_encode_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    for b in input.as_bytes() {
        match *b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => {
                out.push(*b as char);
            }
            _ => {
                out.push('%');
                out.push_str(&format!("{b:02X}"));
            }
        }
    }
    out
}

fn relative_slash_path(root: &Path, target: &Path) -> String {
    let rel = target.strip_prefix(root).unwrap_or(target);
    rel.to_string_lossy().replace('\\', "/")
}

#[derive(Debug, Clone, Serialize)]
pub struct OutputMedia {
    pub name: String,
    pub path: String,
    pub url: String,
    pub download_url: String,
    pub media_type: String,
    pub input_info: MediaInfo,
    pub output_info: MediaInfo,
}

#[derive(Debug, Clone, Serialize)]
pub struct TaskSnapshot {
    pub task_id: String,
    pub inputs: Vec<String>,
    pub status: String,
    pub progress: u8,
    pub shards: usize,
    pub active_shards: usize,
    pub completed_shards: usize,
    pub pid: Option<u32>,
    pub elapsed_sec: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eta_sec: Option<f64>,
    pub command_str: String,
    pub outputs: Vec<OutputMedia>,
    pub error: Option<String>,
    pub logs: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct JobSnapshot {
    pub ok: bool,
    pub job_id: String,
    pub engine: &'static str,
    pub product: String,
    pub executable: String,
    pub status: String,
    pub concurrency: usize,
    pub shards_per_video: usize,
    pub batch_size: usize,
    pub total_files: usize,
    pub total_tasks: usize,
    pub active_workers: usize,
    pub done_tasks: usize,
    pub error_tasks: usize,
    pub cancelled_tasks: usize,
    pub progress: u8,
    pub elapsed_sec: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eta_sec: Option<f64>,
    pub throughput_fps: f64,
    pub outputs: Vec<OutputMedia>,
    pub tasks: Vec<TaskSnapshot>,
}

struct TaskState {
    task_id: String,
    inputs: Vec<String>,
    status: String,
    progress: u8,
    shards: usize,
    active_shards: usize,
    completed_shards: usize,
    pid: Option<u32>,
    started_at: Option<f64>,
    finished_at: Option<f64>,
    command_str: String,
    outputs: Vec<OutputMedia>,
    error: Option<String>,
    logs: Vec<String>,
    shard_out_sec: Vec<f64>,
    total_duration_sec: f64,
}

impl TaskState {
    fn new(task_id: String, inputs: Vec<String>, shards: usize) -> Self {
        Self {
            task_id,
            inputs,
            status: "queued".into(),
            progress: 0,
            shards,
            active_shards: 0,
            completed_shards: 0,
            pid: None,
            started_at: None,
            finished_at: None,
            command_str: String::new(),
            outputs: Vec::new(),
            error: None,
            logs: Vec::new(),
            shard_out_sec: vec![0.0; shards.max(1)],
            total_duration_sec: 0.0,
        }
    }

    fn push_log(&mut self, line: String) {
        if self.logs.len() >= 120 {
            self.logs.drain(0..60);
        }
        self.logs.push(line);
    }

    fn recompute_progress(&mut self) {
        if self.total_duration_sec > 0.0 {
            let done_sec: f64 = self.shard_out_sec.iter().sum();
            let ratio = (done_sec / self.total_duration_sec).clamp(0.0, 1.0);
            let pct = (6.0 + ratio * 90.0).round() as u8;
            self.progress = self.progress.max(pct.min(96));
        }
    }

    fn snapshot(&self) -> TaskSnapshot {
        let elapsed = match self.started_at {
            Some(s) => {
                (((self.finished_at.unwrap_or_else(now_secs)) - s).max(0.0) * 100.0).round() / 100.0
            }
            None => 0.0,
        };
        let eta_sec = if self.status == "running" && self.total_duration_sec > 0.0 && elapsed > 1.5
        {
            let done_sec: f64 = self.shard_out_sec.iter().sum();
            if done_sec > 0.1 {
                let remaining = (self.total_duration_sec - done_sec).max(0.0);
                let rate = done_sec / elapsed;
                if rate > 0.0001 {
                    Some(((remaining / rate) * 10.0).round() / 10.0)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let tail_start = self.logs.len().saturating_sub(30);
        TaskSnapshot {
            task_id: self.task_id.clone(),
            inputs: self.inputs.clone(),
            status: self.status.clone(),
            progress: self.progress,
            shards: self.shards,
            active_shards: self.active_shards,
            completed_shards: self.completed_shards,
            pid: self.pid,
            elapsed_sec: elapsed,
            eta_sec,
            command_str: self.command_str.clone(),
            outputs: self.outputs.clone(),
            error: self.error.clone(),
            logs: self.logs[tail_start..].to_vec(),
        }
    }
}

struct JobInner {
    job_id: String,
    product: String,
    executable: String,
    concurrency: usize,
    shards_per_video: usize,
    batch_size: usize,
    total_files: usize,
    status: String,
    started_at: f64,
    finished_at: Option<f64>,
    tasks: Vec<TaskState>,
}

struct JobHandle {
    inner: Mutex<JobInner>,
    cancelled: AtomicBool,
    active_pids: Mutex<HashMap<String, u32>>,
}

impl JobHandle {
    fn snapshot(&self) -> JobSnapshot {
        let g = self.inner.lock().unwrap();
        let mut done_tasks = 0usize;
        let mut error_tasks = 0usize;
        let mut active_workers = 0usize;
        let mut cancelled_tasks = 0usize;
        let mut pct_sum = 0u64;
        let mut done_files = 0usize;
        let mut all_outputs = Vec::new();
        let mut task_snaps = Vec::with_capacity(g.tasks.len());
        let mut max_eta: Option<f64> = None;

        for t in &g.tasks {
            match t.status.as_str() {
                "done" => {
                    done_tasks += 1;
                    done_files += t.inputs.len();
                }
                "error" => error_tasks += 1,
                "running" => active_workers += t.active_shards.max(1),
                "cancelled" => cancelled_tasks += 1,
                _ => {}
            }
            pct_sum += t.progress as u64;
            all_outputs.extend(t.outputs.clone());
            let snap = t.snapshot();
            if let Some(e) = snap.eta_sec {
                max_eta = Some(max_eta.map_or(e, |cur| cur.max(e)));
            }
            task_snaps.push(snap);
        }

        let total_tasks = g.tasks.len().max(1);
        let progress = (pct_sum / total_tasks as u64).min(100) as u8;
        let elapsed =
            (((g.finished_at.unwrap_or_else(now_secs)) - g.started_at).max(0.01) * 100.0).round()
                / 100.0;
        let throughput = if done_files > 0 {
            ((done_files as f64 / elapsed) * 100.0).round() / 100.0
        } else {
            0.0
        };

        JobSnapshot {
            ok: g.status != "error",
            job_id: g.job_id.clone(),
            engine: "topaz-4k-rs/0.3",
            product: g.product.clone(),
            executable: g.executable.clone(),
            status: g.status.clone(),
            concurrency: g.concurrency,
            shards_per_video: g.shards_per_video,
            batch_size: g.batch_size,
            total_files: g.total_files,
            total_tasks: g.tasks.len(),
            active_workers,
            done_tasks,
            error_tasks,
            cancelled_tasks,
            progress,
            elapsed_sec: elapsed,
            eta_sec: max_eta,
            throughput_fps: throughput,
            outputs: all_outputs,
            tasks: task_snaps,
        }
    }
}

pub struct SubmitRequest {
    pub product: String,
    pub kernel: KernelInfo,
    pub input_files: Vec<PathBuf>,
    pub output_override: Option<PathBuf>,
    pub params: Map<String, Value>,
    pub extra_args: Vec<String>,
    pub concurrency: usize,
    pub shards: Option<usize>,
    pub batch_size: usize,
    pub proxy: Option<String>,
}

pub struct KernelPool {
    dirs: WorkspaceDirs,
    profile: RuntimeProfile,
    jobs: Mutex<HashMap<String, Arc<JobHandle>>>,
    global_sem: Arc<Semaphore>,
    cpu_count: usize,
}

impl KernelPool {
    pub fn new(dirs: WorkspaceDirs, profile: RuntimeProfile, max_global_workers: usize) -> Self {
        let cpu_count = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            dirs,
            profile,
            jobs: Mutex::new(HashMap::new()),
            global_sem: Arc::new(Semaphore::new(max_global_workers.max(1))),
            cpu_count,
        }
    }

    pub fn cpu_count(&self) -> usize {
        self.cpu_count
    }

    pub fn default_shards(&self) -> usize {
        self.profile.recommended_shards
    }

    pub fn profile(&self) -> &RuntimeProfile {
        &self.profile
    }

    pub fn get_job(&self, job_id: &str) -> Option<JobSnapshot> {
        let handle = {
            let guard = self.jobs.lock().unwrap();
            guard.get(job_id).cloned()
        };
        handle.map(|h| h.snapshot())
    }

    pub fn list_jobs(&self) -> Vec<JobSnapshot> {
        let handles: Vec<Arc<JobHandle>> = {
            let guard = self.jobs.lock().unwrap();
            guard.values().cloned().collect()
        };
        let mut snaps: Vec<(f64, JobSnapshot)> = handles
            .into_iter()
            .map(|h| {
                let started = h.inner.lock().unwrap().started_at;
                (started, h.snapshot())
            })
            .collect();
        snaps.sort_by(|a, b| b.0.total_cmp(&a.0));
        snaps.into_iter().take(20).map(|(_, s)| s).collect()
    }

    pub fn cancel_job(&self, job_id: &str) -> bool {
        let handle = {
            let guard = self.jobs.lock().unwrap();
            guard.get(job_id).cloned()
        };
        let Some(handle) = handle else {
            return false;
        };
        handle.cancelled.store(true, Ordering::SeqCst);
        {
            let mut g = handle.inner.lock().unwrap();
            for t in &mut g.tasks {
                if t.status == "queued" {
                    t.status = "cancelled".into();
                }
            }
        }
        let pids: Vec<u32> = {
            let guard = handle.active_pids.lock().unwrap();
            guard.values().copied().collect()
        };
        for pid in pids {
            kill_pid(pid);
        }
        true
    }

    pub fn submit(self: &Arc<Self>, req: SubmitRequest) -> JobSnapshot {
        let job_id = gen_job_id();
        let is_video = req.product == "video";
        let effective_batch = if matches!(req.product.as_str(), "video" | "giga") {
            1
        } else {
            req.batch_size.max(1)
        };

        let chunks: Vec<Vec<PathBuf>> = req
            .input_files
            .chunks(effective_batch)
            .map(|c| c.to_vec())
            .collect();

        let effective_conc = req.concurrency.clamp(1, 64).min(chunks.len().max(1));

        let base_shards = self.profile.recommended_shards;
        let shards_per_video = if is_video {
            match req.shards {
                Some(s) => s.clamp(1, 8),
                None => {
                    if chunks.len() == 1 {
                        base_shards
                    } else {
                        (base_shards / chunks.len().min(base_shards)).max(1)
                    }
                }
            }
        } else {
            1
        };

        let tasks: Vec<TaskState> = chunks
            .iter()
            .enumerate()
            .map(|(idx, chunk)| {
                TaskState::new(
                    format!("{job_id}-{}", idx + 1),
                    chunk
                        .iter()
                        .map(|p| p.to_string_lossy().into_owned())
                        .collect(),
                    shards_per_video,
                )
            })
            .collect();

        let exe_path = req.kernel.executable_path.clone().unwrap_or_default();

        let handle = Arc::new(JobHandle {
            inner: Mutex::new(JobInner {
                job_id: job_id.clone(),
                product: req.product.clone(),
                executable: exe_path,
                concurrency: effective_conc,
                shards_per_video,
                batch_size: effective_batch,
                total_files: req.input_files.len(),
                status: "running".into(),
                started_at: now_secs(),
                finished_at: None,
                tasks,
            }),
            cancelled: AtomicBool::new(false),
            active_pids: Mutex::new(HashMap::new()),
        });

        {
            let mut guard = self.jobs.lock().unwrap();
            guard.insert(job_id.clone(), handle.clone());
        }

        let snap = handle.snapshot();
        let pool = Arc::clone(self);
        tokio::spawn(async move {
            pool.run_batch(handle, req, chunks, effective_conc, shards_per_video)
                .await;
        });

        snap
    }

    async fn run_batch(
        self: Arc<Self>,
        handle: Arc<JobHandle>,
        req: SubmitRequest,
        chunks: Vec<Vec<PathBuf>>,
        concurrency: usize,
        shards_per_video: usize,
    ) {
        let _ = tokio::fs::create_dir_all(&self.dirs.outputs).await;
        let job_sem = Arc::new(Semaphore::new(concurrency.max(1)));
        let req = Arc::new(req);

        let mut joins = Vec::with_capacity(chunks.len());
        for (idx, chunk) in chunks.into_iter().enumerate() {
            let pool = Arc::clone(&self);
            let handle_c = Arc::clone(&handle);
            let req_c = Arc::clone(&req);
            let job_sem_c = Arc::clone(&job_sem);
            joins.push(tokio::spawn(async move {
                let Ok(_permit) = job_sem_c.acquire().await else {
                    return;
                };
                pool.run_single_task(handle_c, idx, chunk, req_c, shards_per_video)
                    .await;
            }));
        }

        for j in joins {
            let _ = j.await;
        }

        let mut g = handle.inner.lock().unwrap();
        g.finished_at = Some(now_secs());
        if handle.cancelled.load(Ordering::SeqCst) {
            g.status = "cancelled".into();
        } else {
            let done_cnt = g.tasks.iter().filter(|t| t.status == "done").count();
            let err_cnt = g.tasks.iter().filter(|t| t.status == "error").count();
            g.status = if err_cnt == 0 {
                "done".into()
            } else if done_cnt > 0 {
                "partial".into()
            } else {
                "error".into()
            };
        }
    }

    async fn run_single_task(
        self: Arc<Self>,
        handle: Arc<JobHandle>,
        task_idx: usize,
        chunk: Vec<PathBuf>,
        req: Arc<SubmitRequest>,
        shards_per_video: usize,
    ) {
        if handle.cancelled.load(Ordering::SeqCst) {
            let mut g = handle.inner.lock().unwrap();
            g.tasks[task_idx].status = "cancelled".into();
            return;
        }

        let task_id = {
            let mut g = handle.inner.lock().unwrap();
            let t = &mut g.tasks[task_idx];
            t.status = "running".into();
            t.started_at = Some(now_secs());
            t.progress = 3;
            t.task_id.clone()
        };

        let exe = PathBuf::from(req.kernel.executable_path.as_deref().unwrap_or_default());
        let ffprobe_path = req.kernel.ffprobe_path.as_deref().map(PathBuf::from);
        let is_video = req.product == "video";

        if is_video {
            let input_path = chunk[0].clone();
            let ffprobe_c = ffprobe_path.clone();
            let input_c = input_path.clone();
            let input_info = tokio::task::spawn_blocking(move || {
                probe_media(&input_c, ffprobe_c.as_deref())
            })
            .await
            .unwrap_or_default();

            let duration_sec = input_info.duration_sec.unwrap_or(0.0);
            let has_temporal_filter = req
                .params
                .get("stabilize")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                || req
                    .params
                    .get("interpolate")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
            let effective_shards = if has_temporal_filter || duration_sec < 3.0 {
                1
            } else {
                shards_per_video.clamp(1, 8)
            };

            let out_target = if let Some(ref custom_out) = req.output_override
                && req.input_files.len() == 1
            {
                if let Some(parent) = custom_out.parent()
                    && !parent.as_os_str().is_empty()
                {
                    let _ = tokio::fs::create_dir_all(parent).await;
                }
                custom_out.clone()
            } else {
                let stem = input_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("video");
                self.dirs.outputs.join(format!("{stem}_{task_id}.mp4"))
            };

            let result = if effective_shards <= 1 {
                self.run_video_single(
                    &handle,
                    task_idx,
                    &task_id,
                    &exe,
                    &input_path,
                    &out_target,
                    &input_info,
                    &req,
                )
                .await
            } else {
                self.run_video_sharded(
                    &handle,
                    task_idx,
                    &task_id,
                    &exe,
                    ffprobe_path.as_deref(),
                    &input_path,
                    &out_target,
                    &input_info,
                    effective_shards,
                    &req,
                )
                .await
            };

            match result {
                Ok(()) => {
                    if handle.cancelled.load(Ordering::SeqCst) {
                        let mut g = handle.inner.lock().unwrap();
                        g.tasks[task_idx].status = "cancelled".into();
                        g.tasks[task_idx].finished_at = Some(now_secs());
                        return;
                    }
                    let out_c = out_target.clone();
                    let fp_c = ffprobe_path.clone();
                    let output_info = tokio::task::spawn_blocking(move || {
                        probe_media(&out_c, fp_c.as_deref())
                    })
                    .await
                    .unwrap_or_default();

                    let rel = relative_slash_path(&self.dirs.root, &out_target);
                    let enc = url_encode_component(&rel);
                    let item = OutputMedia {
                        name: out_target
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("output.mp4")
                            .to_string(),
                        path: out_target.to_string_lossy().into_owned(),
                        url: format!("/api/media?path={enc}"),
                        download_url: format!("/api/media?path={enc}&download=1"),
                        media_type: "video".into(),
                        input_info,
                        output_info,
                    };

                    let mut g = handle.inner.lock().unwrap();
                    let t = &mut g.tasks[task_idx];
                    t.outputs = vec![item];
                    t.progress = 100;
                    t.status = "done".into();
                    t.active_shards = 0;
                    t.finished_at = Some(now_secs());
                }
                Err(err_msg) => {
                    let mut g = handle.inner.lock().unwrap();
                    let t = &mut g.tasks[task_idx];
                    t.active_shards = 0;
                    if handle.cancelled.load(Ordering::SeqCst) {
                        t.status = "cancelled".into();
                    } else {
                        t.status = "error".into();
                        t.error = Some(err_msg.clone());
                        t.push_log(format!("ERROR: {err_msg}"));
                    }
                    t.finished_at = Some(now_secs());
                }
            }
            return;
        }

        // Photo / Gigapixel path
        let stage_dir = self.dirs.outputs.join(format!("_stage_{task_id}"));
        let _ = tokio::fs::create_dir_all(&stage_dir).await;
        let args = if req.product == "photo" {
            build_photo_direct_args(&chunk, &stage_dir, &req.params, &req.extra_args)
        } else {
            build_giga_direct_args(&chunk[0], &stage_dir, &req.params, &req.extra_args)
        };
        let cmd_str = format_command_display(&exe, &args);
        {
            let mut g = handle.inner.lock().unwrap();
            let t = &mut g.tasks[task_idx];
            t.command_str = cmd_str.clone();
            t.push_log(format!("$ {cmd_str}"));
            t.active_shards = 1;
        }

        let res = self
            .spawn_and_stream(
                &handle,
                task_idx,
                0,
                &format!("{task_id}-0"),
                &exe,
                &args,
                None,
                &req,
                1,
            )
            .await;

        let final_res: Result<Vec<OutputMedia>, String> = match res {
            Ok(()) => {
                let mut produced = Vec::new();
                if let Ok(mut rd) = tokio::fs::read_dir(&stage_dir).await {
                    let mut files = Vec::new();
                    while let Ok(Some(ent)) = rd.next_entry().await {
                        let p = ent.path();
                        if p.is_file() {
                            files.push(p);
                        }
                    }
                    files.sort();
                    for (idx, p) in files.into_iter().enumerate() {
                        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
                        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("png");
                        let final_path = self
                            .dirs
                            .outputs
                            .join(format!("{stem}_{task_id}_{idx}.{ext}"));
                        if tokio::fs::rename(&p, &final_path).await.is_ok() {
                            let rel = relative_slash_path(&self.dirs.root, &final_path);
                            let enc = url_encode_component(&rel);
                            let src = &chunk[idx.min(chunk.len() - 1)];
                            produced.push(OutputMedia {
                                name: final_path
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .unwrap_or("out.png")
                                    .to_string(),
                                path: final_path.to_string_lossy().into_owned(),
                                url: format!("/api/media?path={enc}"),
                                download_url: format!("/api/media?path={enc}&download=1"),
                                media_type: "image".into(),
                                input_info: probe_media(src, None),
                                output_info: probe_media(&final_path, None),
                            });
                        }
                    }
                }
                if produced.is_empty() {
                    Err("桌面端内核返回 0 但输出目录为空".into())
                } else {
                    Ok(produced)
                }
            }
            Err(e) => Err(e),
        };
        let _ = tokio::fs::remove_dir_all(&stage_dir).await;

        let mut g = handle.inner.lock().unwrap();
        let t = &mut g.tasks[task_idx];
        t.active_shards = 0;
        t.finished_at = Some(now_secs());
        if handle.cancelled.load(Ordering::SeqCst) {
            t.status = "cancelled".into();
        } else {
            match final_res {
                Ok(items) => {
                    t.outputs = items;
                    t.progress = 100;
                    t.status = "done".into();
                }
                Err(err) => {
                    t.status = "error".into();
                    t.error = Some(err);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_video_single(
        &self,
        handle: &Arc<JobHandle>,
        task_idx: usize,
        task_id: &str,
        exe: &Path,
        input: &Path,
        out_target: &Path,
        input_info: &MediaInfo,
        req: &Arc<SubmitRequest>,
    ) -> Result<(), String> {
        let args = build_video_direct_args(
            input,
            out_target,
            input_info,
            &req.params,
            &req.extra_args,
            self.profile.default_device,
            &self.profile.default_codec,
        );
        let cmd_str = format_command_display(exe, &args);
        {
            let mut g = handle.inner.lock().unwrap();
            let t = &mut g.tasks[task_idx];
            t.shards = 1;
            t.shard_out_sec = vec![0.0];
            t.total_duration_sec = input_info.duration_sec.unwrap_or(0.0);
            t.command_str = cmd_str.clone();
            t.push_log(format!("$ {cmd_str}"));
            t.active_shards = 1;
        }

        let _permit = self
            .global_sem
            .acquire()
            .await
            .map_err(|_| "worker pool closed".to_string())?;
        self.spawn_and_stream(
            handle,
            task_idx,
            0,
            &format!("{task_id}-0"),
            exe,
            &args,
            exe.parent(),
            req,
            1,
        )
        .await?;

        if !out_target.is_file() {
            return Err("Topaz Video 执行返回 0 但未找到输出文件".into());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_video_sharded(
        self: &Arc<Self>,
        handle: &Arc<JobHandle>,
        task_idx: usize,
        task_id: &str,
        exe: &Path,
        ffprobe_bin: Option<&Path>,
        input: &Path,
        final_output: &Path,
        input_info: &MediaInfo,
        shard_count: usize,
        req: &Arc<SubmitRequest>,
    ) -> Result<(), String> {
        let duration_sec = input_info.duration_sec.unwrap_or(0.0);
        let keyframes = if let Some(fp) = ffprobe_bin {
            let inp_c = input.to_path_buf();
            let fp_c = fp.to_path_buf();
            let ld_c = req.kernel.ld_library_path.clone();
            tokio::task::spawn_blocking(move || probe_keyframes(&inp_c, &fp_c, ld_c.as_deref()))
                .await
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        let slices = plan_video_shards(duration_sec, shard_count, &keyframes);
        if slices.len() <= 1 {
            return self
                .run_video_single(
                    handle,
                    task_idx,
                    task_id,
                    exe,
                    input,
                    final_output,
                    input_info,
                    req,
                )
                .await;
        }

        let stage_dir = self.dirs.outputs.join(format!("_shards_{task_id}"));
        tokio::fs::create_dir_all(&stage_dir)
            .await
            .map_err(|e| format!("无法创建分片目录: {e}"))?;

        let aligned_tag = if slices[0].keyframe_aligned {
            "关键帧对齐"
        } else {
            "精确时间切分"
        };
        {
            let mut g = handle.inner.lock().unwrap();
            let t = &mut g.tasks[task_idx];
            t.shards = slices.len();
            t.shard_out_sec = vec![0.0; slices.len()];
            t.total_duration_sec = duration_sec;
            t.push_log(format!(
                "[Rust分片引擎] 启动 {} 路并行分片（{}，总时长 {:.2}s）",
                slices.len(),
                aligned_tag,
                duration_sec
            ));
        }

        let mut shard_outputs = Vec::with_capacity(slices.len());
        let mut joins = Vec::with_capacity(slices.len());
        let total_shards = slices.len();

        for slice in slices {
            let shard_out = stage_dir.join(format!("part_{:02}.mp4", slice.index));
            shard_outputs.push(shard_out.clone());
            let args = build_video_shard_args(
                input,
                &shard_out,
                input_info,
                &req.params,
                &req.extra_args,
                &slice,
                self.profile.default_device,
                &self.profile.default_codec,
            );
            if slice.index == 0 {
                let cmd_str = format_command_display(exe, &args);
                let mut g = handle.inner.lock().unwrap();
                g.tasks[task_idx].command_str = format!("[{total_shards}x分片并行] {cmd_str}");
            }

            let pool = Arc::clone(self);
            let handle_c = Arc::clone(handle);
            let req_c = Arc::clone(req);
            let exe_c = exe.to_path_buf();
            let key = format!("{task_id}-s{}", slice.index);
            joins.push(tokio::spawn(async move {
                let _permit = pool
                    .global_sem
                    .acquire()
                    .await
                    .map_err(|_| "worker pool closed".to_string())?;
                {
                    let mut g = handle_c.inner.lock().unwrap();
                    g.tasks[task_idx].active_shards += 1;
                }
                let r = pool
                    .spawn_and_stream(
                        &handle_c,
                        task_idx,
                        slice.index,
                        &key,
                        &exe_c,
                        &args,
                        exe_c.parent(),
                        &req_c,
                        total_shards,
                    )
                    .await;
                {
                    let mut g = handle_c.inner.lock().unwrap();
                    let t = &mut g.tasks[task_idx];
                    t.active_shards = t.active_shards.saturating_sub(1);
                    if r.is_ok() {
                        t.completed_shards += 1;
                        if slice.index < t.shard_out_sec.len() {
                            t.shard_out_sec[slice.index] = slice.duration_sec;
                            t.recompute_progress();
                        }
                    }
                }
                r
            }));
        }

        let mut first_err: Option<String> = None;
        for j in joins {
            match j.await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                        let pids: Vec<u32> = handle
                            .active_pids
                            .lock()
                            .unwrap()
                            .values()
                            .copied()
                            .collect();
                        for pid in pids {
                            kill_pid(pid);
                        }
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(format!("shard task panic: {e}"));
                    }
                }
            }
        }

        if let Some(err) = first_err {
            let _ = tokio::fs::remove_dir_all(&stage_dir).await;
            return Err(err);
        }
        if handle.cancelled.load(Ordering::SeqCst) {
            let _ = tokio::fs::remove_dir_all(&stage_dir).await;
            return Err("cancelled".into());
        }

        let concat_list = stage_dir.join("concat.txt");
        let mut list_body = String::new();
        for p in &shard_outputs {
            if !p.is_file() {
                let _ = tokio::fs::remove_dir_all(&stage_dir).await;
                return Err(format!("分片输出缺失: {}", p.display()));
            }
            let escaped = p
                .to_string_lossy()
                .replace('\\', "/")
                .replace('\'', "'\\''");
            list_body.push_str(&format!("file '{escaped}'\n"));
        }
        tokio::fs::write(&concat_list, list_body)
            .await
            .map_err(|e| format!("写入拼接清单失败: {e}"))?;

        let has_audio = input_info.has_audio.unwrap_or(true);
        let concat_args =
            build_video_concat_args(&concat_list, input, final_output, &req.params, has_audio);
        {
            let mut g = handle.inner.lock().unwrap();
            let t = &mut g.tasks[task_idx];
            t.progress = 97;
            t.push_log("[Rust分片引擎] 全部分片完成，正在无损拼接并回贴原音轨...".into());
        }

        let concat_res = self
            .spawn_and_stream(
                handle,
                task_idx,
                0,
                &format!("{task_id}-concat"),
                exe,
                &concat_args,
                exe.parent(),
                req,
                1,
            )
            .await;

        let _ = tokio::fs::remove_dir_all(&stage_dir).await;
        concat_res?;

        if !final_output.is_file() {
            return Err("无损拼接返回 0 但未找到最终输出文件".into());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn spawn_and_stream(
        &self,
        handle: &Arc<JobHandle>,
        task_idx: usize,
        shard_idx: usize,
        proc_key: &str,
        exe: &Path,
        args: &[String],
        cwd: Option<&Path>,
        req: &Arc<SubmitRequest>,
        total_shards: usize,
    ) -> Result<(), String> {
        if handle.cancelled.load(Ordering::SeqCst) {
            return Err("cancelled".into());
        }

        let mut cmd = Command::new(exe);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }

        if req.product == "video" {
            if let Some(ref md) = req.kernel.model_dir {
                cmd.env("TVAI_MODEL_DIR", md);
            }
            if let Some(ref mdd) = req.kernel.model_data_dir {
                cmd.env("TVAI_MODEL_DATA_DIR", mdd);
            }
            if let Some(ref ld) = req.kernel.ld_library_path
                && !ld.is_empty()
            {
                cmd.env("LD_LIBRARY_PATH", ld);
            }
            if total_shards > 1 {
                let phys_est = (self.cpu_count / 2).max(2);
                let per_shard_threads = (phys_est / total_shards).max(2);
                cmd.env("OMP_NUM_THREADS", per_shard_threads.to_string());
                cmd.env("MKL_NUM_THREADS", per_shard_threads.to_string());
            }
        }
        if let Some(ref proxy) = req.proxy
            && !proxy.trim().is_empty()
        {
            cmd.env("HTTP_PROXY", proxy.trim());
            cmd.env("HTTPS_PROXY", proxy.trim());
        }

        #[cfg(target_os = "windows")]
        {
            cmd.creation_flags(0x0800_0000);
        }

        let mut child: Child = cmd
            .spawn()
            .map_err(|e| format!("无法启动内核进程 {}: {e}", exe.display()))?;

        if let Some(pid) = child.id() {
            handle
                .active_pids
                .lock()
                .unwrap()
                .insert(proc_key.to_string(), pid);
            let mut g = handle.inner.lock().unwrap();
            if g.tasks[task_idx].pid.is_none() {
                g.tasks[task_idx].pid = Some(pid);
            }
        }

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let err_lines: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

        let h_out = Arc::clone(handle);
        let out_task = tokio::spawn(async move {
            if let Some(out) = stdout {
                let mut reader = BufReader::new(out).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Some(val) = trimmed
                        .strip_prefix("out_time_us=")
                        .or_else(|| trimmed.strip_prefix("out_time_ms="))
                    {
                        if let Ok(us) = val.trim().parse::<i64>()
                            && us > 0
                        {
                            let sec = us as f64 / 1_000_000.0;
                            let mut g = h_out.inner.lock().unwrap();
                            let t = &mut g.tasks[task_idx];
                            if shard_idx < t.shard_out_sec.len() {
                                t.shard_out_sec[shard_idx] = sec;
                                t.recompute_progress();
                            }
                        }
                    } else if let Some(pct) = parse_percent(trimmed) {
                        let mut g = h_out.inner.lock().unwrap();
                        let t = &mut g.tasks[task_idx];
                        t.progress = t.progress.max(pct.clamp(10, 96));
                    }
                }
            }
        });

        let h_err = Arc::clone(handle);
        let err_lines_c = Arc::clone(&err_lines);
        let err_task = tokio::spawn(async move {
            if let Some(err) = stderr {
                let mut reader = BufReader::new(err).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    let seg = line
                        .rsplit('\r')
                        .map(str::trim)
                        .find(|s| !s.is_empty())
                        .unwrap_or("");
                    if seg.is_empty() || seg.starts_with("frame=") {
                        continue;
                    }
                    {
                        let mut buf = err_lines_c.lock().unwrap();
                        if buf.len() >= 100 {
                            buf.drain(0..50);
                        }
                        buf.push(seg.to_string());
                    }
                    let mut g = h_err.inner.lock().unwrap();
                    g.tasks[task_idx].push_log(seg.to_string());
                }
            }
        });

        let status = child
            .wait()
            .await
            .map_err(|e| format!("等待子进程失败: {e}"))?;
        let _ = out_task.await;
        let _ = err_task.await;
        handle.active_pids.lock().unwrap().remove(proc_key);

        if handle.cancelled.load(Ordering::SeqCst) {
            return Err("cancelled".into());
        }
        if !status.success() {
            let code = status.code().unwrap_or(-1);
            let lines = err_lines.lock().unwrap();
            // On Linux with newer NVIDIA drivers (e.g. CUDA 13 / 580+), Topaz 5.x bundled ONNX Runtime
            // occasionally throws `CUDA failure 4: driver shutting down` inside static C++ atexit
            // destructors AFTER FFmpeg has already finished encoding and finalized the MP4 muxer.
            // Accept exit only when both the teardown signature and `muxing overhead:` are present
            // and the output MP4 file on disk is non-empty and probe-valid.
            if is_harmless_cuda_teardown(&lines)
                && let Some(out_arg) = args.last()
                && probe_media(Path::new(out_arg), req.kernel.ffprobe_path.as_deref().map(Path::new))
                    .width
                    .is_some()
            {
                let mut g = handle.inner.lock().unwrap();
                g.tasks[task_idx].push_log(
                    "[Rust内核] 检测到 ONNX Runtime CUDA 退出析构告警，已核验输出封装完整，正常继续".into(),
                );
                return Ok(());
            }
            return Err(extract_error_hint(&lines, code));
        }
        Ok(())
    }
}

fn parse_percent(line: &str) -> Option<u8> {
    let idx = line.find('%')?;
    let prefix = line[..idx].trim_end();
    let digits: String = prefix
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    digits.parse::<u8>().ok()
}

fn is_harmless_cuda_teardown(lines: &[String]) -> bool {
    let has_muxed = lines.iter().any(|l| l.contains("muxing overhead:"));
    let has_cuda_shutdown = lines.iter().any(|l| {
        l.contains("CUDA failure 4: driver shutting down")
            || l.contains("cudaEventDestroy")
    });
    has_muxed && has_cuda_shutdown
}

fn extract_error_hint(lines: &[String], code: i32) -> String {
    for line in lines.iter().rev() {
        let low = line.to_ascii_lowercase();
        if [
            "invalid auth token",
            "login",
            "pro license",
            "error",
            "failed",
            "unknown option",
            "invalid",
            "unable to",
        ]
        .iter()
        .any(|tok| low.contains(tok))
        {
            return format!("exit {code}: {line}");
        }
    }
    let tail_start = lines.len().saturating_sub(3);
    let tail = lines[tail_start..].join(" | ");
    if tail.is_empty() {
        format!("exit {code}")
    } else {
        format!("exit {code}: {tail}")
    }
}

fn kill_pid(pid: u32) {
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(unix)]
    {
        let _ = std::process::Command::new("kill")
            .args(["-9", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}
