use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct ModelEntry {
    pub id: String,
    pub short: String,
    pub name: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuDevice {
    pub index: usize,
    pub name: String,
    pub memory_mb: u64,
    pub driver_version: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RuntimeProfile {
    pub in_colab: bool,
    pub in_docker: bool,
    pub gpus: Vec<GpuDevice>,
    pub default_device: i32,
    pub default_codec: String,
    pub recommended_shards: usize,
    pub profile_label: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct KernelInfo {
    pub id: String,
    pub product_name: String,
    pub installed: bool,
    pub executable_path: Option<String>,
    pub ffprobe_path: Option<String>,
    pub ld_library_path: Option<String>,
    pub search_paths: Vec<String>,
    pub model_dir: Option<String>,
    pub model_data_dir: Option<String>,
    pub auth_present: bool,
    pub auth_file: Option<String>,
    pub model_count: usize,
    pub cached_weights: Vec<String>,
    pub models: Vec<ModelEntry>,
    pub isolated_runtime: bool,
}

#[derive(Debug, Clone)]
pub struct WorkspaceDirs {
    pub root: PathBuf,
    pub testdata: PathBuf,
    pub uploads: PathBuf,
    pub outputs: PathBuf,
}

/// Normalize `std::fs::canonicalize` paths on Windows by stripping the `\\?\` verbatim prefix
/// so external binaries like FFmpeg and `concat.txt` receive standard drive paths (`D:\...`).
pub fn clean_path(p: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let s = p.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    p
}

impl WorkspaceDirs {
    pub fn from_root(root: PathBuf) -> Self {
        let abs = clean_path(fs::canonicalize(&root).unwrap_or(root));
        Self {
            testdata: abs.join("testdata"),
            uploads: abs.join(".web_uploads"),
            outputs: abs.join(".web_outputs"),
            root: abs,
        }
    }
}

pub fn detect_runtime_profile(shards_override: Option<usize>) -> RuntimeProfile {
    let in_colab = env::var("COLAB_RELEASE_TAG").is_ok()
        || env::var("COLAB_GPU").is_ok()
        || Path::new("/content").is_dir() && Path::new("/usr/local/lib/python3.10/dist-packages/google/colab").exists()
        || Path::new("/content").is_dir() && Path::new("/usr/local/lib/python3.11/dist-packages/google/colab").exists()
        || Path::new("/content").is_dir() && Path::new("/usr/local/lib/python3.12/dist-packages/google/colab").exists();
    let in_docker = Path::new("/.dockerenv").is_file();
    let gpus = detect_nvidia_gpus();

    let (mut default_device, mut default_codec, mut recommended_shards, profile_label) =
        choose_defaults(in_colab, &gpus);

    if let Ok(v) = env::var("TOPYAZ_DEFAULT_DEVICE")
        && let Ok(dev) = v.trim().parse::<i32>()
    {
        default_device = dev;
    }
    if let Ok(v) = env::var("TOPYAZ_DEFAULT_CODEC")
        && !v.trim().is_empty()
    {
        default_codec = v.trim().to_string();
    }
    if let Some(s) = shards_override {
        recommended_shards = s.clamp(1, 8);
    }

    RuntimeProfile {
        in_colab,
        in_docker,
        gpus,
        default_device,
        default_codec,
        recommended_shards,
        profile_label,
    }
}

pub fn choose_defaults(in_colab: bool, gpus: &[GpuDevice]) -> (i32, String, usize, String) {
    if cfg!(target_os = "macos") {
        return (
            0,
            "hevc_videotoolbox".to_string(),
            1,
            "macOS Metal GPU".to_string(),
        );
    }
    if cfg!(target_os = "windows") {
        if let Some(gpu) = gpus.first()
            && gpu.memory_mb >= 6144
        {
            return (
                0,
                "h264_nvenc".to_string(),
                1,
                format!("Windows GPU ({})", gpu.name),
            );
        }
        return (
            -1,
            "h264_mf".to_string(),
            2,
            "Windows CPU · 2 路分片并行".to_string(),
        );
    }

    // Linux (Google Colab / Docker / GPU server)
    if let Some(gpu) = gpus.first() {
        let prefix = if in_colab { "Colab GPU" } else { "Linux GPU" };
        if gpu.memory_mb >= 4096 {
            let gb = ((gpu.memory_mb as f64) / 1024.0).round() as u64;
            // T4 (16GB) / L4 (24GB) / A100 (40-80GB): GPU TensorRT + NVENC hardware encoding
            return (
                0,
                "h264_nvenc".to_string(),
                1,
                format!("{prefix} ({} · {}GB)", gpu.name, gb),
            );
        }
        // Small VRAM GPU (e.g. 2GB Quadro P400): CPU inference + NVENC encoding
        return (
            -1,
            "h264_nvenc".to_string(),
            2,
            format!("Linux CPU + NVENC ({})", gpu.name),
        );
    }

    let label = if in_colab {
        "Colab CPU · 2 路分片并行".to_string()
    } else {
        "Linux CPU · 2 路分片并行".to_string()
    };
    (-1, "libx264".to_string(), 2, label)
}

fn detect_nvidia_gpus() -> Vec<GpuDevice> {
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut gpus = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() >= 3 {
            let mem = parts[1].parse::<u64>().unwrap_or(0);
            gpus.push(GpuDevice {
                index: idx,
                name: parts[0].to_string(),
                memory_mb: mem,
                driver_version: parts[2].to_string(),
            });
        }
    }
    gpus
}

pub fn discover_kernels(dirs: &WorkspaceDirs) -> BTreeMap<String, KernelInfo> {
    let mut map = BTreeMap::new();
    map.insert("video".to_string(), discover_video(dirs));
    map.insert("photo".to_string(), discover_photo());
    map.insert("giga".to_string(), discover_giga());
    map
}

fn first_existing_file(paths: &[PathBuf]) -> Option<PathBuf> {
    paths.iter().find(|p| p.is_file()).cloned()
}

fn build_linux_ld_library_path(exe: Option<&Path>) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let mut dirs: Vec<String> = Vec::new();
        if let Some(bin) = exe
            && let Some(bin_dir) = bin.parent()
        {
            if let Some(topaz_root) = bin_dir.parent() {
                let lib_dir = topaz_root.join("lib");
                if lib_dir.is_dir() {
                    dirs.push(lib_dir.to_string_lossy().into_owned());
                }
            }
            if bin_dir.is_dir() {
                dirs.push(bin_dir.to_string_lossy().into_owned());
            }
        }
        if let Ok(existing) = env::var("LD_LIBRARY_PATH")
            && !existing.trim().is_empty()
        {
            dirs.push(existing);
        }
        if dirs.is_empty() {
            None
        } else {
            Some(dirs.join(":"))
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = exe;
        None
    }
}

fn find_video_auth_file(dirs: &WorkspaceDirs, model_dir: Option<&str>, model_data_dir: Option<&str>) -> Option<String> {
    let mut cands: Vec<PathBuf> = vec![
        PathBuf::from("/auth/auth.tpz"),
        PathBuf::from("/models/auth.tpz"),
        dirs.root.join("auth").join("auth.tpz"),
        dirs.root.join("data").join("auth").join("auth.tpz"),
    ];
    if let Some(d) = model_data_dir {
        cands.push(PathBuf::from(d).join("auth.tpz"));
    }
    if let Some(d) = model_dir {
        cands.push(PathBuf::from(d).join("auth.tpz"));
    }
    for d in [
        "/opt/TopazVideoAIBETA/models",
        "/opt/TopazVideoAI/models",
        "/opt/TopazVideo/models",
    ] {
        cands.push(PathBuf::from(d).join("auth.tpz"));
    }
    for p in cands {
        if let Ok(meta) = fs::metadata(&p)
            && meta.is_file()
            && meta.len() > 0
        {
            return Some(p.to_string_lossy().into_owned());
        }
    }
    None
}

fn discover_video(dirs: &WorkspaceDirs) -> KernelInfo {
    let mut search = Vec::new();
    let mut isolated = false;

    if let Ok(env_ff) = env::var("TOPAZ_FFMPEG")
        && !env_ff.trim().is_empty()
    {
        search.push(PathBuf::from(env_ff.trim()));
    }

    #[cfg(target_os = "windows")]
    {
        for rel in ["runtime_tv7\\ffmpeg.exe", "runtime_tv\\ffmpeg.exe"] {
            search.push(dirs.root.join(rel));
        }
        for root in windows_program_roots() {
            search.push(root.join("Topaz Labs LLC\\Topaz Video AI\\ffmpeg.exe"));
            search.push(root.join("Topaz Labs LLC\\Topaz Video\\ffmpeg.exe"));
        }
    }

    #[cfg(target_os = "macos")]
    {
        search.push(PathBuf::from(
            "/Applications/Topaz Video.app/Contents/MacOS/ffmpeg",
        ));
        search.push(PathBuf::from(
            "/Applications/Topaz Video AI.app/Contents/MacOS/ffmpeg",
        ));
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        search.push(PathBuf::from("/opt/TopazVideoAIBETA/bin/ffmpeg"));
        search.push(PathBuf::from("/opt/TopazVideoAI/bin/ffmpeg"));
        search.push(PathBuf::from("/opt/TopazVideo/bin/ffmpeg"));
        search.push(PathBuf::from("/opt/video-ai/bin/ffmpeg"));
    }

    let exe = first_existing_file(&search);
    if let Some(ref p) = exe {
        let s = p.to_string_lossy().to_ascii_lowercase();
        if s.contains("runtime_tv7") || s.contains("runtime_tv") {
            isolated = true;
        }
    }

    let ffprobe = find_ffprobe(exe.as_deref());
    let ld_library_path = build_linux_ld_library_path(exe.as_deref());
    let prefer_tv7 = exe
        .as_deref()
        .map(|p| p.to_string_lossy().to_ascii_lowercase().contains("runtime_tv7"))
        .unwrap_or(false);

    let (model_dir, models, mut weights) = scan_video_models(prefer_tv7);
    let model_data_dir = env::var("TVAI_MODEL_DATA_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            if cfg!(target_os = "linux") && Path::new("/models").is_dir() {
                Some("/models".to_string())
            } else {
                model_dir.clone()
            }
        });

    // Also scan model_data_dir for cached .tz weight files (e.g. Google Drive / /models mount).
    if let Some(ref mdd) = model_data_dir
        && model_dir.as_deref() != Some(mdd.as_str())
        && let Ok(rd) = fs::read_dir(mdd)
    {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.eq_ignore_ascii_case("tz"))
                    .unwrap_or(false)
                && let Some(name) = p.file_name().and_then(|s| s.to_str())
                && name != "tvai.tz"
                && !weights.iter().any(|w| w == name)
            {
                weights.push(name.to_string());
            }
        }
        weights.sort();
    }

    let auth_file = find_video_auth_file(dirs, model_dir.as_deref(), model_data_dir.as_deref());

    KernelInfo {
        id: "video".to_string(),
        product_name: "Topaz Video AI".to_string(),
        installed: exe.is_some(),
        executable_path: exe.map(|p| p.to_string_lossy().into_owned()),
        ffprobe_path: ffprobe.map(|p| p.to_string_lossy().into_owned()),
        ld_library_path,
        search_paths: search
            .into_iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
        model_dir,
        model_data_dir,
        auth_present: auth_file.is_some(),
        auth_file,
        model_count: models.len(),
        cached_weights: weights,
        models,
        isolated_runtime: isolated,
    }
}

fn find_ffprobe(video_ffmpeg: Option<&Path>) -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        "ffprobe.exe"
    } else {
        "ffprobe"
    };
    if let Some(ff) = video_ffmpeg
        && let Some(parent) = ff.parent()
    {
        let sibling = parent.join(exe_name);
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join(exe_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn discover_photo() -> KernelInfo {
    let mut search = Vec::new();
    if let Ok(v) = env::var("TOPAZ_PHOTO_BIN")
        && !v.trim().is_empty()
    {
        search.push(PathBuf::from(v.trim()));
    }
    #[cfg(target_os = "windows")]
    {
        for root in windows_program_roots() {
            search.push(root.join("Topaz Labs LLC\\Topaz Photo AI\\tpai.exe"));
            search.push(root.join("Topaz Labs LLC\\Topaz Photo\\tpai.exe"));
        }
    }
    #[cfg(target_os = "macos")]
    {
        search.push(PathBuf::from(
            "/Applications/Topaz Photo AI.app/Contents/Resources/bin/tpai",
        ));
        search.push(PathBuf::from(
            "/Applications/Topaz Photo.app/Contents/Resources/bin/tpai",
        ));
    }
    let exe = first_existing_file(&search);
    KernelInfo {
        id: "photo".to_string(),
        product_name: "Topaz Photo AI".to_string(),
        installed: exe.is_some(),
        executable_path: exe.map(|p| p.to_string_lossy().into_owned()),
        ffprobe_path: None,
        ld_library_path: None,
        search_paths: search
            .into_iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
        model_dir: None,
        model_data_dir: None,
        auth_present: false,
        auth_file: None,
        model_count: 0,
        cached_weights: Vec::new(),
        models: Vec::new(),
        isolated_runtime: false,
    }
}

fn discover_giga() -> KernelInfo {
    let mut search = Vec::new();
    if let Ok(v) = env::var("TOPAZ_GIGAPIXEL_BIN")
        && !v.trim().is_empty()
    {
        search.push(PathBuf::from(v.trim()));
    }
    #[cfg(target_os = "windows")]
    {
        for root in windows_program_roots() {
            search.push(root.join("Topaz Labs LLC\\Topaz Gigapixel AI\\gigapixel.exe"));
            search.push(root.join("Topaz Labs LLC\\Topaz Gigapixel\\gigapixel.exe"));
        }
    }
    #[cfg(target_os = "macos")]
    {
        search.push(PathBuf::from(
            "/Applications/Topaz Gigapixel AI.app/Contents/Resources/bin/gigapixel",
        ));
        search.push(PathBuf::from(
            "/Applications/Topaz Gigapixel.app/Contents/Resources/bin/gigapixel",
        ));
    }
    let exe = first_existing_file(&search);
    KernelInfo {
        id: "giga".to_string(),
        product_name: "Topaz Gigapixel AI".to_string(),
        installed: exe.is_some(),
        executable_path: exe.map(|p| p.to_string_lossy().into_owned()),
        ffprobe_path: None,
        ld_library_path: None,
        search_paths: search
            .into_iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
        model_dir: None,
        model_data_dir: None,
        auth_present: false,
        auth_file: None,
        model_count: 0,
        cached_weights: Vec::new(),
        models: Vec::new(),
        isolated_runtime: false,
    }
}

#[cfg(target_os = "windows")]
fn windows_program_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    for raw in [
        env::var("ProgramFiles").ok(),
        Some("D:\\Program Files".to_string()),
        Some("C:\\Program Files".to_string()),
    ]
    .into_iter()
    .flatten()
    {
        let p = PathBuf::from(raw);
        if !roots.contains(&p) {
            roots.push(p);
        }
    }
    roots
}

fn video_model_dir_candidates(prefer_tv7: bool) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    // Only TVAI_MODEL_DIR overrides the model JSON definition directory.
    // TVAI_MODEL_DATA_DIR is the writable weight cache (e.g. /models or Google Drive) and is checked last.
    if let Ok(v) = env::var("TVAI_MODEL_DIR")
        && !v.trim().is_empty()
    {
        dirs.push(PathBuf::from(v.trim()));
    }

    #[cfg(target_os = "windows")]
    {
        let mut bases = Vec::new();
        for raw in [
            env::var("ProgramData").ok(),
            Some("D:\\ProgramData".to_string()),
            Some("C:\\ProgramData".to_string()),
            env::var("ProgramFiles").ok(),
            Some("D:\\Program Files".to_string()),
            Some("C:\\Program Files".to_string()),
        ]
        .into_iter()
        .flatten()
        {
            let p = PathBuf::from(raw);
            if !bases.contains(&p) {
                bases.push(p);
            }
        }
        let rels = if prefer_tv7 {
            [
                "Topaz Labs LLC\\Topaz Video AI\\models",
                "Topaz Labs LLC\\Topaz Video\\models",
            ]
        } else {
            [
                "Topaz Labs LLC\\Topaz Video\\models",
                "Topaz Labs LLC\\Topaz Video AI\\models",
            ]
        };
        for base in bases {
            for rel in rels {
                dirs.push(base.join(rel));
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        let _ = prefer_tv7;
        dirs.push(PathBuf::from(
            "/Applications/Topaz Video.app/Contents/Resources/models",
        ));
        dirs.push(PathBuf::from(
            "/Applications/Topaz Video AI.app/Contents/Resources/models",
        ));
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        let _ = prefer_tv7;
        dirs.push(PathBuf::from("/opt/TopazVideoAIBETA/models"));
        dirs.push(PathBuf::from("/opt/TopazVideoAI/models"));
        dirs.push(PathBuf::from("/opt/TopazVideo/models"));
        dirs.push(PathBuf::from("/opt/video-ai/models"));
        dirs.push(PathBuf::from("/models"));
    }

    if let Ok(v) = env::var("TVAI_MODEL_DATA_DIR")
        && !v.trim().is_empty()
    {
        dirs.push(PathBuf::from(v.trim()));
    }

    dirs
}

fn scan_video_models(prefer_tv7: bool) -> (Option<String>, Vec<ModelEntry>, Vec<String>) {
    scan_video_models_in(&video_model_dir_candidates(prefer_tv7))
}

fn scan_video_models_in(candidates: &[PathBuf]) -> (Option<String>, Vec<ModelEntry>, Vec<String>) {
    let mut fallback: Option<(String, Vec<String>)> = None;
    for dir in candidates {
        if !dir.is_dir() {
            continue;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        let mut models = Vec::new();
        let mut weights = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext == "tz" {
                if let Some(name) = path.file_name().and_then(|s| s.to_str())
                    && name != "tvai.tz"
                {
                    weights.push(name.to_string());
                }
            } else if ext == "json" {
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_string();
                let mut display = stem.clone();
                let mut short = stem.clone();
                if let Ok(raw) = fs::read(&path)
                    && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw)
                    && let Some(obj) = val.as_object()
                {
                    if let Some(s) = obj
                        .get("displayName")
                        .or_else(|| obj.get("name"))
                        .or_else(|| obj.get("shortName"))
                        .and_then(|v| v.as_str())
                    {
                        display = s.to_string();
                    }
                    if let Some(s) = obj
                        .get("shortName")
                        .or_else(|| obj.get("code"))
                        .and_then(|v| v.as_str())
                    {
                        short = s.to_string();
                    }
                }
                models.push(ModelEntry {
                    id: stem,
                    short,
                    name: display,
                });
            }
        }
        models.sort_by(|a, b| a.id.cmp(&b.id));
        weights.sort();
        if !models.is_empty() {
            return (Some(dir.to_string_lossy().into_owned()), models, weights);
        }
        if fallback.is_none() {
            fallback = Some((dir.to_string_lossy().into_owned(), weights));
        }
    }
    if let Some((dir, weights)) = fallback {
        return (Some(dir), Vec::new(), weights);
    }
    (None, Vec::new(), Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_models_skips_weight_only_data_dir() {
        let base = std::env::temp_dir().join(format!("topaz_4k_scan_test_{}", std::process::id()));
        let data_dir = base.join("models_cache");
        let def_dir = base.join("opt_models");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&data_dir).unwrap();
        fs::create_dir_all(&def_dir).unwrap();
        fs::write(data_dir.join("prob-v4.tz"), b"weights").unwrap();
        fs::write(def_dir.join("prob-4.json"), br#"{"displayName":"Proteus v4","shortName":"prob-4"}"#).unwrap();

        let (found_dir, models, _) = scan_video_models_in(&[data_dir, def_dir.clone()]);
        assert_eq!(found_dir.as_deref(), Some(def_dir.to_string_lossy().as_ref()));
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "prob-4");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn defaults_select_colab_t4_gpu_when_linux() {
        if cfg!(target_os = "linux") {
            let t4 = vec![GpuDevice {
                index: 0,
                name: "Tesla T4".into(),
                memory_mb: 15360,
                driver_version: "550.54.15".into(),
            }];
            let (dev, codec, shards, label) = choose_defaults(true, &t4);
            assert_eq!(dev, 0);
            assert_eq!(codec, "h264_nvenc");
            assert_eq!(shards, 1);
            assert!(label.contains("Colab GPU"));
        }
    }
}
