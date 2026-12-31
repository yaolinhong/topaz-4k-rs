use std::env;
use std::io::{self, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Map, Value, json};
use tokio::net::TcpListener;

use topaz_4k_rs::discover::{
    WorkspaceDirs, detect_runtime_profile, discover_kernels,
};
use topaz_4k_rs::engine::{KernelPool, SubmitRequest};
use topaz_4k_rs::probe::probe_media;
use topaz_4k_rs::server::{AppState, build_router, detect_lan_ip};

enum Command {
    Serve(ServeArgs),
    Doctor { root: PathBuf, json: bool },
    Probe { input: PathBuf, root: PathBuf, json: bool },
    Upscale(UpscaleArgs),
    Help,
    Version,
}

struct ServeArgs {
    host: String,
    port: u16,
    root: PathBuf,
    shards: Option<usize>,
    max_workers: usize,
    proxy: String,
    daemon: bool,
    log_file: Option<PathBuf>,
}

struct UpscaleArgs {
    input: PathBuf,
    output: Option<PathBuf>,
    root: PathBuf,
    preset: Option<String>,
    model: String,
    scale: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    device: Option<i32>,
    codec: Option<String>,
    quality: Option<u32>,
    audio_codec: String,
    shards: Option<usize>,
    json: bool,
}

fn default_root() -> PathBuf {
    env::var("TOPAZ_WORK_ROOT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

fn default_proxy() -> String {
    env::var("TOPYAZ_DEFAULT_PROXY").unwrap_or_default()
}

fn parse_cli() -> Result<Command, String> {
    let raw: Vec<String> = env::args().skip(1).collect();
    let Some(first) = raw.first().map(String::as_str) else {
        return parse_serve(&[]);
    };
    match first {
        "-h" | "--help" | "help" => Ok(Command::Help),
        "-V" | "--version" | "version" => Ok(Command::Version),
        "serve" => parse_serve(&raw[1..]),
        "doctor" => parse_doctor(&raw[1..]),
        "probe" => parse_probe(&raw[1..]),
        "upscale" => parse_upscale(&raw[1..]),
        _ if first.starts_with('-') => parse_serve(&raw),
        other => Err(format!("未知子命令: {other}（使用 --help 查看用法）")),
    }
}

fn parse_serve(args: &[String]) -> Result<Command, String> {
    let mut host = "0.0.0.0".to_string();
    let mut port: u16 = env::var("PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(9878);
    let mut root = default_root();
    let mut shards: Option<usize> = env::var("TOPAZ_DEFAULT_SHARDS")
        .ok()
        .and_then(|s| s.parse().ok());
    let mut max_workers: usize = env::var("TOPAZ_MAX_WORKERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let mut proxy = default_proxy();
    let mut daemon = false;
    let mut log_file: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => return Ok(Command::Help),
            "-V" | "--version" => return Ok(Command::Version),
            "--host" => {
                i += 1;
                host = args.get(i).ok_or("--host 缺少值")?.clone();
            }
            "--port" => {
                i += 1;
                port = args
                    .get(i)
                    .ok_or("--port 缺少值")?
                    .parse()
                    .map_err(|_| "--port 必须是 1..65535")?;
            }
            "--root" => {
                i += 1;
                root = PathBuf::from(args.get(i).ok_or("--root 缺少值")?);
            }
            "--shards" => {
                i += 1;
                let v = args.get(i).ok_or("--shards 缺少值")?;
                if !v.eq_ignore_ascii_case("auto") {
                    shards = Some(v.parse().map_err(|_| "--shards 必须是数字或 auto")?);
                }
            }
            "--max-workers" => {
                i += 1;
                max_workers = args
                    .get(i)
                    .ok_or("--max-workers 缺少值")?
                    .parse()
                    .map_err(|_| "--max-workers 必须是正整数")?;
            }
            "--proxy" => {
                i += 1;
                proxy = args.get(i).ok_or("--proxy 缺少值")?.clone();
            }
            "--daemon" => daemon = true,
            "--log-file" => {
                i += 1;
                log_file = Some(PathBuf::from(args.get(i).ok_or("--log-file 缺少值")?));
            }
            other => return Err(format!("serve 未知参数: {other}")),
        }
        i += 1;
    }

    Ok(Command::Serve(ServeArgs {
        host,
        port,
        root,
        shards,
        max_workers: max_workers.clamp(1, 32),
        proxy,
        daemon,
        log_file,
    }))
}

fn parse_doctor(args: &[String]) -> Result<Command, String> {
    let mut root = default_root();
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_out = true,
            "--root" => {
                i += 1;
                root = PathBuf::from(args.get(i).ok_or("--root 缺少值")?);
            }
            "-h" | "--help" => return Ok(Command::Help),
            other => return Err(format!("doctor 未知参数: {other}")),
        }
        i += 1;
    }
    Ok(Command::Doctor {
        root,
        json: json_out,
    })
}

fn parse_probe(args: &[String]) -> Result<Command, String> {
    let mut input: Option<PathBuf> = None;
    let mut root = default_root();
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_out = true,
            "--root" => {
                i += 1;
                root = PathBuf::from(args.get(i).ok_or("--root 缺少值")?);
            }
            "-h" | "--help" => return Ok(Command::Help),
            arg if !arg.starts_with('-') && input.is_none() => input = Some(PathBuf::from(arg)),
            other => return Err(format!("probe 未知参数: {other}")),
        }
        i += 1;
    }
    let input = input.ok_or("probe 需要指定媒体文件路径，例如: topaz-4k probe input.mp4")?;
    Ok(Command::Probe {
        input,
        root,
        json: json_out,
    })
}

fn parse_upscale(args: &[String]) -> Result<Command, String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut root = default_root();
    let mut preset: Option<String> = Some("4k".into());
    let mut model = "prob-4".to_string();
    let mut scale: Option<String> = None;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut device: Option<i32> = None;
    let mut codec: Option<String> = None;
    let mut quality: Option<u32> = Some(16);
    let mut audio_codec = "copy".to_string();
    let mut shards: Option<usize> = None;
    let mut json_out = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => return Ok(Command::Help),
            "--json" => json_out = true,
            "-o" | "--output" => {
                i += 1;
                output = Some(PathBuf::from(args.get(i).ok_or("-o 缺少输出路径")?));
            }
            "--root" => {
                i += 1;
                root = PathBuf::from(args.get(i).ok_or("--root 缺少路径")?);
            }
            "--preset" => {
                i += 1;
                let v = args.get(i).ok_or("--preset 缺少值")?;
                preset = if v.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(v.clone())
                };
            }
            "--model" | "-m" => {
                i += 1;
                model = args.get(i).ok_or("--model 缺少值")?.clone();
            }
            "--scale" | "-s" => {
                i += 1;
                scale = Some(args.get(i).ok_or("--scale 缺少值")?.clone());
                preset = None;
            }
            "--width" => {
                i += 1;
                width = Some(
                    args.get(i)
                        .ok_or("--width 缺少值")?
                        .parse()
                        .map_err(|_| "--width 必须是正整数")?,
                );
                preset = None;
            }
            "--height" => {
                i += 1;
                height = Some(
                    args.get(i)
                        .ok_or("--height 缺少值")?
                        .parse()
                        .map_err(|_| "--height 必须是正整数")?,
                );
                preset = None;
            }
            "--device" => {
                i += 1;
                let v = args.get(i).ok_or("--device 缺少值")?;
                if !v.eq_ignore_ascii_case("auto") {
                    device = Some(v.parse().map_err(|_| "--device 必须是整数或 auto")?);
                }
            }
            "--codec" => {
                i += 1;
                let v = args.get(i).ok_or("--codec 缺少值")?;
                if !v.eq_ignore_ascii_case("auto") {
                    codec = Some(v.clone());
                }
            }
            "--quality" | "-q" => {
                i += 1;
                quality = Some(
                    args.get(i)
                        .ok_or("--quality 缺少值")?
                        .parse()
                        .map_err(|_| "--quality 必须是正整数")?,
                );
            }
            "--audio-codec" => {
                i += 1;
                audio_codec = args.get(i).ok_or("--audio-codec 缺少值")?.clone();
            }
            "--shards" => {
                i += 1;
                let v = args.get(i).ok_or("--shards 缺少值")?;
                if !v.eq_ignore_ascii_case("auto") {
                    shards = Some(v.parse().map_err(|_| "--shards 必须是数字或 auto")?);
                }
            }
            arg if !arg.starts_with('-') && input.is_none() => input = Some(PathBuf::from(arg)),
            other => return Err(format!("upscale 未知参数: {other}")),
        }
        i += 1;
    }

    let input = input.ok_or("upscale 需要指定输入视频，例如: topaz-4k upscale in.mp4 -o out_4k.mp4")?;
    Ok(Command::Upscale(UpscaleArgs {
        input,
        output,
        root,
        preset,
        model,
        scale,
        width,
        height,
        device,
        codec,
        quality,
        audio_codec,
        shards,
        json: json_out,
    }))
}

fn print_help() {
    println!(
        "topaz-4k {} — Rust single-binary Topaz Video AI 4K server & CLI (Colab GPU / Docker / Windows / macOS)

USAGE:
  topaz-4k [serve] [OPTIONS]             启动极简 4K Web 服务（默认端口 9878）
  topaz-4k upscale <INPUT> [OPTIONS]     命令行一键 4K 分片并行超分
  topaz-4k probe <FILE> [--json]         零进程媒体头探测
  topaz-4k doctor [--json]               检查 GPU、Topaz 内核、模型与授权状态

SERVE OPTIONS:
  --host <ADDR>         监听地址（默认 0.0.0.0）
  --port <PORT>         监听端口（默认 $PORT 或 9878）
  --root <DIR>          工作目录（默认当前目录）
  --shards <N|auto>     单视频并行分片数（GPU 默认 1，CPU 默认 2）
  --max-workers <N>     全局最大并发子进程数（默认 4）
  --proxy <URL>         下载模型权重时透传的 HTTP(S) 代理
  --daemon              后台脱离运行（保留当前会话上下文）
  --log-file <PATH>     守护模式日志文件路径

UPSCALE OPTIONS:
  -o, --output <PATH>   输出 MP4 路径（默认 <stem>_4k.mp4）
  --preset <4k|none>    分辨率预设（默认 4k 等比 UHD）
  -m, --model <ID>      Topaz 模型 ID 或别名（默认 prob-4 / proteus / ahq-12 / amq-13）
  -s, --scale <N>       指定放大倍数（如 2、4；设置后关闭 4k 预设）
  --device <auto|0|-1>  推理设备（Colab GPU 自动 0，CPU 自动 -1）
  --codec <auto|...>    编码器（Colab GPU 自动 h264_nvenc，macOS 自动 hevc_videotoolbox）
  -q, --quality <N>     量化质量（默认 16）
  --shards <auto|N>     并行分片数（默认按硬件自动）
  --json                输出结构化 JSON 结果",
        env!("CARGO_PKG_VERSION")
    );
}

fn spawn_detached_self(args: &ServeArgs) -> ! {
    use std::fs::OpenOptions;
    use std::process::{Command as ProcCmd, Stdio};

    let exe = env::current_exe().expect("failed to resolve current executable");
    let mut cmd = ProcCmd::new(&exe);
    cmd.args([
        "serve",
        "--host",
        &args.host,
        "--port",
        &args.port.to_string(),
        "--root",
        &args.root.to_string_lossy(),
        "--max-workers",
        &args.max_workers.to_string(),
    ]);
    if let Some(s) = args.shards {
        cmd.args(["--shards", &s.to_string()]);
    }
    if !args.proxy.is_empty() {
        cmd.args(["--proxy", &args.proxy]);
    }
    cmd.stdin(Stdio::null());

    if let Some(ref lf) = args.log_file {
        let out_f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(lf)
            .expect("failed to open log file");
        let err_f = out_f.try_clone().expect("failed to clone log handle");
        cmd.stdout(Stdio::from(out_f)).stderr(Stdio::from(err_f));
    } else {
        cmd.stdout(Stdio::null()).stderr(Stdio::null());
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const FLAGS: u32 = 0x0000_0008 | 0x0000_0200 | 0x0800_0000;
        cmd.creation_flags(FLAGS);
    }

    let child = cmd.spawn().expect("failed to spawn detached server");
    println!("Launched detached topaz-4k PID={}", child.id());
    std::process::exit(0);
}

#[tokio::main]
async fn main() -> ExitCode {
    let cmd = match parse_cli() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };

    match cmd {
        Command::Help => {
            print_help();
            ExitCode::SUCCESS
        }
        Command::Version => {
            println!("topaz-4k {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Command::Doctor { root, json: as_json } => run_doctor(root, as_json),
        Command::Probe {
            input,
            root,
            json: as_json,
        } => run_probe(&input, root, as_json),
        Command::Upscale(args) => run_upscale(args).await,
        Command::Serve(args) => {
            if args.daemon {
                spawn_detached_self(&args);
            }
            run_serve(args).await
        }
    }
}

fn run_doctor(root: PathBuf, as_json: bool) -> ExitCode {
    let dirs = WorkspaceDirs::from_root(root);
    let profile = detect_runtime_profile(None);
    let kernels = discover_kernels(&dirs);
    let video = kernels.get("video");
    let ready = video.map(|v| v.installed).unwrap_or(false);

    if as_json {
        let out = json!({
            "ok": ready,
            "version": env!("CARGO_PKG_VERSION"),
            "platform": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "root": dirs.root,
            "profile": profile,
            "kernels": kernels,
        });
        println!("{}", serde_json::to_string_pretty(&out).unwrap());
    } else {
        println!(
            "topaz-4k doctor (v{} | {}/{})",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS,
            std::env::consts::ARCH
        );
        println!("  Profile      : {}", profile.profile_label);
        println!(
            "  Colab/Docker : colab={} docker={}",
            profile.in_colab, profile.in_docker
        );
        if profile.gpus.is_empty() {
            println!("  GPU          : none detected (CPU mode)");
        } else {
            for g in &profile.gpus {
                println!(
                    "  GPU [{}]      : {} ({} MiB, driver {})",
                    g.index, g.name, g.memory_mb, g.driver_version
                );
            }
        }
        println!(
            "  Defaults     : device={} codec={} shards={}",
            profile.default_device, profile.default_codec, profile.recommended_shards
        );
        if let Some(v) = video {
            println!(
                "  Topaz Video  : {} ({})",
                if v.installed { "READY" } else { "MISSING" },
                v.executable_path.as_deref().unwrap_or("not found")
            );
            println!(
                "  Models       : {} definitions | {} cached .tz | dir={}",
                v.model_count,
                v.cached_weights.len(),
                v.model_dir.as_deref().unwrap_or("-")
            );
            println!(
                "  Data / Auth  : data_dir={} | auth={}",
                v.model_data_dir.as_deref().unwrap_or("-"),
                v.auth_file.as_deref().unwrap_or("trial (no auth.tpz)")
            );
        }
    }
    if ready {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(10)
    }
}

fn run_probe(input: &Path, root: PathBuf, as_json: bool) -> ExitCode {
    if !input.is_file() {
        eprintln!("error: 文件不存在: {}", input.display());
        return ExitCode::from(2);
    }
    let dirs = WorkspaceDirs::from_root(root);
    let kernels = discover_kernels(&dirs);
    let ffprobe = kernels
        .get("video")
        .and_then(|k| k.ffprobe_path.as_deref())
        .map(Path::new);
    let info = probe_media(input, ffprobe);
    if as_json {
        println!("{}", serde_json::to_string_pretty(&info).unwrap());
    } else {
        println!("File       : {}", input.display());
        println!("Size       : {} ({} B)", info.size_text, info.size_bytes);
        if let Some(ref res) = info.resolution {
            println!("Resolution : {res}");
        }
        if let Some(ref c) = info.codec {
            println!("Codec      : {c}");
        }
        if let Some(d) = info.duration_sec {
            println!("Duration   : {d:.2}s");
        }
        if let Some(f) = info.fps {
            println!("FPS        : {f:.3}");
        }
        if let Some(n) = info.nb_frames {
            println!("Frames     : {n}");
        }
        if let Some(a) = info.has_audio {
            println!("Audio      : {a}");
        }
    }
    ExitCode::SUCCESS
}

async fn run_upscale(args: UpscaleArgs) -> ExitCode {
    if !args.input.is_file() {
        eprintln!("error: 输入视频不存在: {}", args.input.display());
        return ExitCode::from(2);
    }
    let dirs = WorkspaceDirs::from_root(args.root);
    let profile = detect_runtime_profile(args.shards);
    let kernels = discover_kernels(&dirs);
    let Some(video_kernel) = kernels.get("video").cloned() else {
        eprintln!("error: 内部内核配置缺失");
        return ExitCode::from(10);
    };
    if !video_kernel.installed {
        eprintln!(
            "error: 未找到原生 Topaz Video AI 内核（不兜底）。已探测: {}",
            video_kernel.search_paths.join(", ")
        );
        return ExitCode::from(10);
    }

    let output_path = args.output.unwrap_or_else(|| {
        let stem = args
            .input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        args.input
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!("{stem}_4k.mp4"))
    });

    let mut params = Map::new();
    if let Some(ref p) = args.preset {
        params.insert("preset".into(), Value::String(p.clone()));
    }
    params.insert("model".into(), Value::String(args.model));
    if let Some(ref s) = args.scale {
        params.insert("scale".into(), Value::String(s.clone()));
    }
    if let Some(w) = args.width {
        params.insert("width".into(), json!(w));
    }
    if let Some(h) = args.height {
        params.insert("height".into(), json!(h));
    }
    if let Some(d) = args.device {
        params.insert("device".into(), json!(d));
    }
    if let Some(ref c) = args.codec {
        params.insert("codec".into(), Value::String(c.clone()));
    }
    if let Some(q) = args.quality {
        params.insert("quality".into(), json!(q));
    }
    params.insert("audio_codec".into(), Value::String(args.audio_codec));

    let pool = Arc::new(KernelPool::new(dirs, profile.clone(), 8));
    let job = pool.submit(SubmitRequest {
        product: "video".into(),
        kernel: video_kernel,
        input_files: vec![args.input],
        output_override: Some(output_path),
        params,
        extra_args: Vec::new(),
        concurrency: 1,
        shards: args.shards,
        batch_size: 1,
        proxy: None,
    });

    let mut last_pct = 255u8;
    loop {
        tokio::time::sleep(Duration::from_millis(500)).await;
        let Some(snap) = pool.get_job(&job.job_id) else {
            break;
        };
        if !args.json && snap.progress != last_pct {
            let eta = snap
                .eta_sec
                .map(|e| format!(" | ETA {e:.1}s"))
                .unwrap_or_default();
            eprint!(
                "\r[topaz-4k] {}% | shards={} | active={} | elapsed={:.1}s{}   ",
                snap.progress, snap.shards_per_video, snap.active_workers, snap.elapsed_sec, eta
            );
            let _ = io::stderr().flush();
            last_pct = snap.progress;
        }
        if matches!(
            snap.status.as_str(),
            "done" | "partial" | "error" | "cancelled"
        ) {
            if !args.json {
                eprintln!();
            }
            if args.json {
                println!("{}", serde_json::to_string_pretty(&snap).unwrap());
            } else if snap.status == "done" {
                if let Some(out) = snap.outputs.first() {
                    println!(
                        "Done: {} ({} -> {}, {}, {:.2}s)",
                        out.path,
                        out.input_info.resolution.as_deref().unwrap_or("-"),
                        out.output_info.resolution.as_deref().unwrap_or("-"),
                        out.output_info.size_text,
                        snap.elapsed_sec
                    );
                }
            } else {
                let err = snap
                    .tasks
                    .iter()
                    .filter_map(|t| t.error.as_deref())
                    .collect::<Vec<_>>()
                    .join("; ");
                eprintln!("Failed ({}): {err}", snap.status);
            }
            return if snap.status == "done" {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            };
        }
    }
    ExitCode::from(1)
}

async fn run_serve(args: ServeArgs) -> ExitCode {
    let dirs = WorkspaceDirs::from_root(args.root);
    let state = AppState::new(dirs.clone(), args.max_workers, args.shards, args.proxy);
    let video_ready = state
        .kernels_snapshot(false)
        .get("video")
        .map(|k| (k.installed, k.executable_path.clone(), k.model_count, k.auth_present))
        .unwrap_or((false, None, 0, false));
    let profile = state.profile.clone();

    let router = build_router(state);
    let addr: SocketAddr = format!("{}:{}", args.host, args.port)
        .parse()
        .expect("invalid listen address");
    let listener = TcpListener::bind(addr)
        .await
        .unwrap_or_else(|e| panic!("failed to bind {addr}: {e}"));
    let lan_ip = detect_lan_ip();

    println!(
        "topaz-4k {} listening on http://{}:{} (LAN: http://{}:{})",
        env!("CARGO_PKG_VERSION"),
        args.host,
        args.port,
        lan_ip,
        args.port
    );
    println!(
        "  profile={} | device={} | codec={} | shards={} | max_workers={}",
        profile.profile_label,
        profile.default_device,
        profile.default_codec,
        profile.recommended_shards,
        args.max_workers
    );
    println!(
        "  root={} | video_ready={} ({}) | models={} | auth={}",
        dirs.root.display(),
        video_ready.0,
        video_ready.1.as_deref().unwrap_or("none"),
        video_ready.2,
        video_ready.3
    );

    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .expect("server error");
    ExitCode::SUCCESS
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    println!("shutting down topaz-4k...");
}
