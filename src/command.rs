use std::path::Path;

use serde_json::{Map, Value};

use crate::probe::{MediaInfo, calc_4k_dimensions};

#[derive(Debug, Clone)]
pub struct ShardSlice {
    pub index: usize,
    pub start_sec: f64,
    pub duration_sec: f64,
    pub is_last: bool,
    pub keyframe_aligned: bool,
}

pub fn resolve_model_alias(raw: &str) -> String {
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "proteus" | "proteus-v4" => "prob-4".into(),
        "artemis" | "artemis-hq" | "artemis_hq" => "ahq-12".into(),
        "artemis-mq" | "artemis_mq" => "amq-13".into(),
        "artemis-lq" | "artemis_lq" => "alq-13".into(),
        "iris" => "iris-2".into(),
        "nyx" => "nyx-3".into(),
        "gaia" => "ghq-5".into(),
        "rhea" => "rhea-1".into(),
        "apollo" => "apo-8".into(),
        "chronos" => "chr-2".into(),
        "chronos-fast" | "chronos_fast" => "chf-3".into(),
        _ => trimmed.to_string(),
    }
}

pub fn parse_extra_args(raw: Option<&Value>) -> Vec<String> {
    let Some(v) = raw else {
        return Vec::new();
    };
    if let Some(arr) = v.as_array() {
        return arr
            .iter()
            .filter_map(|x| x.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
    }
    let Some(s) = v.as_str() else {
        return Vec::new();
    };
    split_shell_words(s)
}

fn split_shell_words(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in input.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => cur.push(ch),
            None if ch == '\'' || ch == '"' => quote = Some(ch),
            None if ch.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn param_str(params: &Map<String, Value>, key: &str) -> Option<String> {
    match params.get(key)? {
        Value::String(s) => {
            let t = s.trim();
            if t.is_empty() || t.eq_ignore_ascii_case("auto") {
                None
            } else {
                Some(t.to_string())
            }
        }
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn param_bool(params: &Map<String, Value>, key: &str, default: bool) -> bool {
    params.get(key).and_then(Value::as_bool).unwrap_or(default)
}

fn param_u32(params: &Map<String, Value>, key: &str) -> Option<u32> {
    match params.get(key)? {
        Value::Number(n) => n.as_u64().and_then(|v| u32::try_from(v).ok()),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

fn param_i32(params: &Map<String, Value>, key: &str) -> Option<i32> {
    match params.get(key)? {
        Value::Number(n) => n.as_i64().and_then(|v| i32::try_from(v).ok()),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

pub fn build_video_filter_chain(
    params: &Map<String, Value>,
    input_info: &MediaInfo,
    default_device: i32,
) -> String {
    let mut filters = Vec::new();
    let device = param_i32(params, "device").unwrap_or(default_device);

    if param_bool(params, "stabilize", false) {
        let stb_model = resolve_model_alias(
            &param_str(params, "stabilize_model").unwrap_or_else(|| "ref-2".to_string()),
        );
        let mut stb = vec![format!("model={stb_model}")];
        if let Some(s) = param_str(params, "stabilize_smoothness") {
            stb.push(format!("smoothness={s}"));
        }
        stb.push(format!("device={device}"));
        filters.push(format!("tvai_stb={}", stb.join(":")));
    }

    let mut width = param_u32(params, "width");
    let mut height = param_u32(params, "height");
    if param_str(params, "preset").as_deref() == Some("4k") && width.is_none() && height.is_none() {
        let (tw, th) = calc_4k_dimensions(
            input_info.width.unwrap_or(1920),
            input_info.height.unwrap_or(1080),
        );
        width = Some(tw);
        height = Some(th);
    }

    let model = resolve_model_alias(
        &param_str(params, "model").unwrap_or_else(|| "prob-4".to_string()),
    );
    let mut up = vec![format!("model={model}")];
    if width.is_some() || height.is_some() {
        up.push("scale=0".to_string());
        if let Some(w) = width {
            up.push(format!("w={w}"));
        }
        if let Some(h) = height {
            up.push(format!("h={h}"));
        }
    } else {
        let scale = param_str(params, "scale").unwrap_or_else(|| "2".to_string());
        up.push(format!("scale={scale}"));
    }

    for (pkey, fkey) in [
        ("denoise", "noise"),
        ("details", "details"),
        ("halo", "halo"),
        ("blur", "blur"),
        ("compression", "compression"),
    ] {
        if let Some(v) = param_str(params, pkey) {
            up.push(format!("{fkey}={v}"));
        }
    }
    up.push(format!("device={device}"));
    if let Some(vram) = param_str(params, "vram") {
        up.push(format!("vram={vram}"));
    }
    if let Some(inst) = param_str(params, "instances") {
        up.push(format!("instances={inst}"));
    }
    filters.push(format!("tvai_up={}", up.join(":")));

    // Topaz `tvai_up` runs at discrete neural scales (2x/4x), so when an explicit target resolution
    // (such as `preset=4k`: 1344x768 -> 4x 5376x3072 -> 3780x2160) is requested, append Lanczos
    // supersampling scale identically to Topaz Video AI Desktop GUI (also keeps width <= 4096 for h264_nvenc).
    if let (Some(w), Some(h)) = (width, height) {
        filters.push(format!("scale=w={w}:h={h}:flags=bilinear:threads=0"));
    }

    if param_bool(params, "interpolate", false)
        && let Some(fps) = param_str(params, "fps")
    {
        let fi_model = resolve_model_alias(
            &param_str(params, "interpolate_model").unwrap_or_else(|| "chr-2".to_string()),
        );
        let fi = [
            format!("model={fi_model}"),
            format!("fps={fps}"),
            format!("device={device}"),
        ];
        filters.push(format!("tvai_fi={}", fi.join(":")));
    }

    if let Some(custom) = param_str(params, "custom_filters") {
        filters.push(custom);
    }
    filters.join(",")
}

fn push_video_codec_args(cmd: &mut Vec<String>, params: &Map<String, Value>, default_codec: &str) {
    let codec = param_str(params, "codec").unwrap_or_else(|| default_codec.to_string());
    let quality = param_str(params, "quality").unwrap_or_else(|| "18".to_string());

    if codec == "copy" {
        cmd.extend(["-c:v".into(), "copy".into()]);
    } else if codec.ends_with("_videotoolbox") {
        cmd.extend([
            "-c:v".into(),
            codec,
            "-pix_fmt".into(),
            "yuv420p".into(),
            "-allow_sw".into(),
            "1".into(),
            "-q:v".into(),
            quality,
        ]);
    } else if codec.ends_with("_nvenc") {
        cmd.extend([
            "-c:v".into(),
            codec,
            "-preset".into(),
            "p4".into(),
            "-rc".into(),
            "vbr".into(),
            "-cq".into(),
            quality,
            "-b:v".into(),
            "0".into(),
            "-pix_fmt".into(),
            "yuv420p".into(),
        ]);
    } else if codec.ends_with("_mf") {
        let mf_q = quality
            .parse::<f64>()
            .map(|q| {
                let v = if q <= 51.0 {
                    (100.0 - q).round() as i32
                } else {
                    q.round() as i32
                };
                v.clamp(1, 100)
            })
            .unwrap_or(82);
        cmd.extend([
            "-c:v".into(),
            codec,
            "-rate_control".into(),
            "quality".into(),
            "-quality".into(),
            mf_q.to_string(),
            "-pix_fmt".into(),
            "yuv420p".into(),
        ]);
    } else if codec.ends_with("_qsv") {
        cmd.extend([
            "-c:v".into(),
            codec,
            "-global_quality".into(),
            quality,
            "-pix_fmt".into(),
            "nv12".into(),
        ]);
    } else if codec.starts_with("prores") {
        cmd.extend(["-c:v".into(), codec, "-profile:v".into(), "3".into()]);
    } else if codec == "libvpx-vp9" {
        cmd.extend([
            "-c:v".into(),
            codec,
            "-crf".into(),
            quality,
            "-b:v".into(),
            "0".into(),
            "-pix_fmt".into(),
            "yuv420p".into(),
        ]);
    } else {
        cmd.extend([
            "-c:v".into(),
            codec,
            "-crf".into(),
            quality,
            "-pix_fmt".into(),
            "yuv420p".into(),
        ]);
    }
}

/// Build direct single-process Topaz Video command.
pub fn build_video_direct_args(
    input: &Path,
    output: &Path,
    input_info: &MediaInfo,
    params: &Map<String, Value>,
    extra_args: &[String],
    default_device: i32,
    default_codec: &str,
) -> Vec<String> {
    let mut args = vec![
        "-hide_banner".into(),
        "-nostdin".into(),
        "-y".into(),
        "-i".into(),
        input.to_string_lossy().into_owned(),
        "-vf".into(),
        build_video_filter_chain(params, input_info, default_device),
    ];
    push_video_codec_args(&mut args, params, default_codec);

    if matches!(
        output
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("mp4" | "mov" | "m4v")
    ) {
        args.extend(["-movflags".into(), "+faststart".into()]);
    }

    let audio_codec = param_str(params, "audio_codec").unwrap_or_else(|| "copy".to_string());
    if audio_codec == "copy" {
        args.extend(["-c:a".into(), "copy".into()]);
    } else {
        args.extend(["-c:a".into(), audio_codec, "-b:a".into(), "192k".into()]);
    }

    args.extend(extra_args.iter().cloned());
    args.extend([
        "-progress".into(),
        "pipe:1".into(),
        output.to_string_lossy().into_owned(),
    ]);
    args
}

/// Build a single shard Topaz Video command (video-only, muxed lossless at end).
/// Always places `-ss` before `-i` for fast accurate input-seek, and omits `-t` on the final shard.
#[allow(clippy::too_many_arguments)]
pub fn build_video_shard_args(
    input: &Path,
    shard_out: &Path,
    input_info: &MediaInfo,
    params: &Map<String, Value>,
    extra_args: &[String],
    shard: &ShardSlice,
    default_device: i32,
    default_codec: &str,
) -> Vec<String> {
    let mut args = vec!["-hide_banner".into(), "-nostdin".into(), "-y".into()];
    if shard.start_sec > 0.0005 {
        args.extend(["-ss".into(), format!("{:.6}", shard.start_sec)]);
    }
    args.extend(["-i".into(), input.to_string_lossy().into_owned()]);
    if !shard.is_last {
        args.extend(["-t".into(), format!("{:.6}", shard.duration_sec)]);
    }
    args.extend([
        "-vf".into(),
        build_video_filter_chain(params, input_info, default_device),
    ]);
    push_video_codec_args(&mut args, params, default_codec);
    args.push("-an".into());
    args.extend(extra_args.iter().cloned());
    args.extend([
        "-progress".into(),
        "pipe:1".into(),
        shard_out.to_string_lossy().into_owned(),
    ]);
    args
}

/// Build lossless concat + original audio remux command.
pub fn build_video_concat_args(
    concat_list: &Path,
    original_input: &Path,
    final_output: &Path,
    params: &Map<String, Value>,
    has_audio: bool,
) -> Vec<String> {
    let mut args = vec![
        "-hide_banner".into(),
        "-nostdin".into(),
        "-y".into(),
        "-f".into(),
        "concat".into(),
        "-safe".into(),
        "0".into(),
        "-i".into(),
        concat_list.to_string_lossy().into_owned(),
    ];
    if has_audio {
        args.extend([
            "-i".into(),
            original_input.to_string_lossy().into_owned(),
            "-map".into(),
            "0:v:0".into(),
            "-map".into(),
            "1:a?".into(),
            "-c:v".into(),
            "copy".into(),
        ]);
        let audio_codec = param_str(params, "audio_codec").unwrap_or_else(|| "copy".to_string());
        if audio_codec == "copy" {
            args.extend(["-c:a".into(), "copy".into()]);
        } else {
            args.extend(["-c:a".into(), audio_codec, "-b:a".into(), "192k".into()]);
        }
        args.push("-shortest".into());
    } else {
        args.extend(["-c".into(), "copy".into()]);
    }
    args.extend([
        "-movflags".into(),
        "+faststart".into(),
        final_output.to_string_lossy().into_owned(),
    ]);
    args
}

/// Compute shard intervals. Prefers keyframe-aligned boundaries when well-spaced keyframes exist.
pub fn plan_video_shards(
    duration_sec: f64,
    requested_shards: usize,
    keyframes: &[f64],
) -> Vec<ShardSlice> {
    let k = requested_shards.clamp(1, 16);
    if k <= 1 || duration_sec < 2.0 {
        return vec![ShardSlice {
            index: 0,
            start_sec: 0.0,
            duration_sec: duration_sec.max(0.0),
            is_last: true,
            keyframe_aligned: true,
        }];
    }

    if keyframes.len() >= k {
        let mut cuts = vec![0.0f64];
        let mut ok = true;
        for i in 1..k {
            let target = duration_sec * (i as f64) / (k as f64);
            let prev = *cuts.last().unwrap();
            let candidate = keyframes
                .iter()
                .copied()
                .filter(|&kf| kf > prev + 0.5 && kf < duration_sec - 0.5)
                .min_by(|a, b| (a - target).abs().total_cmp(&(b - target).abs()));
            if let Some(kf) = candidate {
                let seg_len = duration_sec / (k as f64);
                if (kf - target).abs() <= seg_len * 0.45 {
                    cuts.push(kf);
                } else {
                    ok = false;
                    break;
                }
            } else {
                ok = false;
                break;
            }
        }
        if ok && cuts.len() == k {
            cuts.push(duration_sec);
            return (0..k)
                .map(|i| ShardSlice {
                    index: i,
                    start_sec: cuts[i],
                    duration_sec: (cuts[i + 1] - cuts[i]).max(0.05),
                    is_last: i + 1 == k,
                    keyframe_aligned: true,
                })
                .collect();
        }
    }

    let seg = duration_sec / (k as f64);
    (0..k)
        .map(|i| {
            let start = seg * (i as f64);
            let dur = if i + 1 == k {
                (duration_sec - start).max(0.05)
            } else {
                seg
            };
            ShardSlice {
                index: i,
                start_sec: start,
                duration_sec: dur,
                is_last: i + 1 == k,
                keyframe_aligned: false,
            }
        })
        .collect()
}

pub fn build_photo_direct_args(
    inputs: &[std::path::PathBuf],
    output_dir: &Path,
    params: &Map<String, Value>,
    extra_args: &[String],
) -> Vec<String> {
    let mut args = vec!["--cli".to_string()];
    for inp in inputs {
        args.push(inp.to_string_lossy().into_owned());
    }
    args.extend(["-o".into(), output_dir.to_string_lossy().into_owned()]);
    if let Some(fmt) = param_str(params, "format")
        && !fmt.eq_ignore_ascii_case("preserve")
    {
        args.extend(["-f".into(), fmt]);
    }
    if param_bool(params, "overwrite", true) {
        args.push("--overwrite".into());
    }
    args.extend(extra_args.iter().cloned());
    args
}

pub fn build_giga_direct_args(
    input: &Path,
    output_dir: &Path,
    params: &Map<String, Value>,
    extra_args: &[String],
) -> Vec<String> {
    let mut args = vec![
        "--cli".into(),
        "-i".into(),
        input.to_string_lossy().into_owned(),
        "-o".into(),
        output_dir.to_string_lossy().into_owned(),
    ];
    for (k, flag) in [
        ("model", "--model"),
        ("scale", "--scale"),
        ("denoise", "--denoise"),
        ("sharpen", "--sharpen"),
        ("face_recovery", "--face-recovery"),
    ] {
        if let Some(v) = param_str(params, k) {
            args.extend([flag.into(), v]);
        }
    }
    args.extend(extra_args.iter().cloned());
    args
}

pub fn format_command_display(executable: &Path, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(quote_arg(&executable.to_string_lossy()));
    for a in args {
        parts.push(quote_arg(a));
    }
    parts.join(" ")
}

fn quote_arg(s: &str) -> String {
    if s.is_empty() || s.contains([' ', '\t', '"', '\'', '&', '|', ';', '(', ')']) {
        format!("\"{}\"", s.replace('"', "\\\""))
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn filter_chain_4k_preset_and_aliases() {
        let mut params = Map::new();
        params.insert("preset".into(), json!("4k"));
        params.insert("model".into(), json!("proteus"));
        let info = MediaInfo {
            width: Some(1344),
            height: Some(768),
            ..Default::default()
        };
        let vf = build_video_filter_chain(&params, &info, 0);
        assert_eq!(
            vf,
            "tvai_up=model=prob-4:scale=0:w=3780:h=2160:device=0,scale=w=3780:h=2160:flags=bilinear:threads=0"
        );
    }

    #[test]
    fn nvenc_args_include_preset_and_vbr() {
        let mut params = Map::new();
        params.insert("codec".into(), json!("h264_nvenc"));
        params.insert("quality".into(), json!(16));
        let args = build_video_direct_args(
            Path::new("in.mp4"),
            Path::new("out.mp4"),
            &MediaInfo::default(),
            &params,
            &[],
            0,
            "h264_nvenc",
        );
        let joined = args.join(" ");
        assert!(joined.contains("-c:v h264_nvenc -preset p4 -rc vbr -cq 16 -b:v 0"));
        assert!(joined.contains("-movflags +faststart"));
    }

    #[test]
    fn shard_plan_uses_keyframes_and_marks_last() {
        let kfs = vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0];
        let plan = plan_video_shards(12.0, 3, &kfs);
        assert_eq!(plan.len(), 3);
        assert!(plan.iter().all(|s| s.keyframe_aligned));
        assert!(!plan[0].is_last && !plan[1].is_last && plan[2].is_last);
        let args_last = build_video_shard_args(
            Path::new("in.mp4"),
            Path::new("p2.mp4"),
            &MediaInfo::default(),
            &Map::new(),
            &[],
            &plan[2],
            0,
            "h264_nvenc",
        );
        assert!(!args_last.contains(&"-t".to_string()));
        assert!(!args_last.contains(&"-video_track_timescale".to_string()));
    }
}
