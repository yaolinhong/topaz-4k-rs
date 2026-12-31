use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

pub const VIDEO_EXTS: &[&str] = &["mp4", "mov", "mkv", "webm", "avi", "m4v", "ts", "mts"];
pub const IMAGE_EXTS: &[&str] = &[
    "jpg", "jpeg", "png", "tif", "tiff", "webp", "bmp", "dng", "raw", "cr2", "nef", "arw",
];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MediaInfo {
    pub size_bytes: u64,
    pub size_text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolution: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub codec: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_sec: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fps: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nb_frames: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_audio: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    path: PathBuf,
    size: u64,
    mtime_nanos: u128,
}

fn probe_cache() -> &'static Mutex<HashMap<CacheKey, MediaInfo>> {
    static CACHE: OnceLock<Mutex<HashMap<CacheKey, MediaInfo>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn format_size(num_bytes: u64) -> String {
    let mut size = num_bytes as f64;
    for unit in ["B", "KB", "MB", "GB"] {
        if size < 1024.0 || unit == "GB" {
            return if unit == "B" {
                format!("{num_bytes} B")
            } else {
                format!("{size:.1} {unit}")
            };
        }
        size /= 1024.0;
    }
    format!("{num_bytes} B")
}

pub fn ext_lower(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default()
}

pub fn is_video_path(path: &Path) -> bool {
    let ext = ext_lower(path);
    VIDEO_EXTS.contains(&ext.as_str())
}

pub fn is_image_path(path: &Path) -> bool {
    let ext = ext_lower(path);
    IMAGE_EXTS.contains(&ext.as_str())
}

/// Compute aspect-preserving 4K UHD target dimensions (even width/height, within 3840x2160 or 2160x3840).
pub fn calc_4k_dimensions(width: u32, height: u32) -> (u32, u32) {
    let iw = if width == 0 { 1920 } else { width } as f64;
    let ih = if height == 0 { 1080 } else { height } as f64;
    let (max_w, max_h) = if iw >= ih {
        (3840.0, 2160.0)
    } else {
        (2160.0, 3840.0)
    };
    let ratio = (max_w / iw).min(max_h / ih);
    let tw = ((iw * ratio / 2.0).round() as u32 * 2).max(2);
    let th = ((ih * ratio / 2.0).round() as u32 * 2).max(2);
    (tw, th)
}

/// Probe media metadata using zero-subprocess ISO BMFF / image parsing first, cached by (path, size, mtime).
pub fn probe_media(path: &Path, ffprobe_bin: Option<&Path>) -> MediaInfo {
    let Ok(meta) = std::fs::metadata(path) else {
        return MediaInfo::default();
    };
    if !meta.is_file() {
        return MediaInfo::default();
    }
    let size = meta.len();
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    let key = CacheKey {
        path: path.to_path_buf(),
        size,
        mtime_nanos,
    };
    if let Ok(guard) = probe_cache().lock()
        && let Some(cached) = guard.get(&key)
    {
        return cached.clone();
    }

    let mut info = MediaInfo {
        size_bytes: size,
        size_text: format_size(size),
        ..MediaInfo::default()
    };

    let ext = ext_lower(path);
    if is_video_path(path) {
        let mut fast_ok = false;
        if matches!(ext.as_str(), "mp4" | "mov" | "m4v")
            && let Some(mp4) = parse_isobmff(path, size)
        {
            info.width = mp4.width;
            info.height = mp4.height;
            if let (Some(w), Some(h)) = (mp4.width, mp4.height) {
                info.resolution = Some(format!("{w}x{h}"));
            }
            info.codec = mp4.codec;
            info.duration_sec = mp4.duration_sec.map(|d| (d * 100.0).round() / 100.0);
            info.fps = mp4.fps.map(|f| (f * 1000.0).round() / 1000.0);
            info.nb_frames = mp4.nb_frames;
            info.has_audio = Some(mp4.has_audio);
            fast_ok = info.width.is_some() && info.duration_sec.is_some();
        }
        if !fast_ok
            && let Some(bin) = ffprobe_bin
            && let Some(ff) = probe_via_ffprobe(path, bin)
        {
            if info.width.is_none() {
                info.width = ff.width;
            }
            if info.height.is_none() {
                info.height = ff.height;
            }
            if let (Some(w), Some(h)) = (info.width, info.height) {
                info.resolution = Some(format!("{w}x{h}"));
            }
            if info.codec.is_none() {
                info.codec = ff.codec;
            }
            if info.duration_sec.is_none() {
                info.duration_sec = ff.duration_sec;
            }
            if info.fps.is_none() {
                info.fps = ff.fps;
            }
            if info.nb_frames.is_none() {
                info.nb_frames = ff.nb_frames;
            }
            if info.has_audio.is_none() {
                info.has_audio = ff.has_audio;
            }
        }
    } else if let Some((w, h, fmt)) = parse_image_dimensions(path) {
        info.width = Some(w);
        info.height = Some(h);
        info.resolution = Some(format!("{w}x{h}"));
        info.format = Some(fmt);
    }

    if let Ok(mut guard) = probe_cache().lock() {
        if guard.len() > 2048 {
            guard.clear();
        }
        guard.insert(key, info.clone());
    }
    info
}

/// Probe video keyframe timestamps in seconds using ffprobe packet index (no decoding).
pub fn probe_keyframes(path: &Path, ffprobe_bin: &Path, ld_library_path: Option<&str>) -> Vec<f64> {
    let mut cmd = Command::new(ffprobe_bin);
    cmd.args([
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-skip_frame",
        "nokey",
        "-show_entries",
        "packet=pts_time,flags",
        "-of",
        "csv=p=0",
    ])
    .arg(path);
    if let Some(ld) = ld_library_path
        && !ld.is_empty()
    {
        cmd.env("LD_LIBRARY_PATH", ld);
    }
    let Ok(out) = cmd.output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut kfs = Vec::new();
    for line in text.lines() {
        let mut parts = line.split(',');
        let Some(ts_raw) = parts.next() else {
            continue;
        };
        let flags = parts.next().unwrap_or("");
        if !flags.contains('K') {
            continue;
        }
        if let Ok(ts) = ts_raw.trim().parse::<f64>()
            && ts.is_finite()
            && ts >= 0.0
        {
            kfs.push(ts);
        }
    }
    kfs.sort_by(|a, b| a.total_cmp(b));
    kfs.dedup_by(|a, b| (*a - *b).abs() < 0.001);
    kfs
}

#[derive(Debug, Default)]
struct IsoBmffMeta {
    width: Option<u32>,
    height: Option<u32>,
    codec: Option<String>,
    duration_sec: Option<f64>,
    fps: Option<f64>,
    nb_frames: Option<u64>,
    has_audio: bool,
}

fn read_u32_be(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

fn read_u64_be(b: &[u8]) -> u64 {
    u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

fn read_u16_be(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}

/// Zero-copy-seek ISO BMFF (MP4/MOV) parser. Skips `mdat` boxes and reads only `moov` (up to 16 MB).
fn parse_isobmff(path: &Path, file_size: u64) -> Option<IsoBmffMeta> {
    let mut file = File::open(path).ok()?;
    let mut pos: u64 = 0;
    let mut header = [0u8; 16];

    while pos + 8 <= file_size {
        file.seek(SeekFrom::Start(pos)).ok()?;
        let n = file.read(&mut header[..8]).ok()?;
        if n < 8 {
            break;
        }
        let size32 = read_u32_be(&header[0..4]) as u64;
        let kind: [u8; 4] = [header[4], header[5], header[6], header[7]];
        let (box_size, header_len) = if size32 == 1 {
            if file.read_exact(&mut header[8..16]).is_err() {
                break;
            }
            (read_u64_be(&header[8..16]), 16u64)
        } else if size32 == 0 {
            (file_size.saturating_sub(pos), 8u64)
        } else {
            (size32, 8u64)
        };

        if box_size < header_len || pos + box_size > file_size {
            break;
        }

        if &kind == b"moov" {
            let payload_len = (box_size - header_len) as usize;
            if payload_len == 0 || payload_len > 16 * 1024 * 1024 {
                return None;
            }
            let mut moov = vec![0u8; payload_len];
            file.read_exact(&mut moov).ok()?;
            return Some(parse_moov(&moov));
        }
        pos += box_size;
    }
    None
}

fn iter_boxes(data: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 8 <= data.len() {
        let size32 = read_u32_be(&data[off..off + 4]) as usize;
        let mut kind = [0u8; 4];
        kind.copy_from_slice(&data[off + 4..off + 8]);
        let (box_size, hdr) = if size32 == 1 {
            if off + 16 > data.len() {
                break;
            }
            let s64 = read_u64_be(&data[off + 8..off + 16]) as usize;
            (s64, 16)
        } else if size32 == 0 {
            (data.len() - off, 8)
        } else {
            (size32, 8)
        };
        if box_size < hdr || off + box_size > data.len() {
            break;
        }
        out.push((kind, &data[off + hdr..off + box_size]));
        off += box_size;
    }
    out
}

fn parse_moov(moov: &[u8]) -> IsoBmffMeta {
    let mut meta = IsoBmffMeta::default();
    for (kind, payload) in iter_boxes(moov) {
        match &kind {
            b"mvhd" => {
                if payload.len() >= 20 {
                    let version = payload[0];
                    if version == 0 && payload.len() >= 20 {
                        let timescale = read_u32_be(&payload[12..16]) as f64;
                        let duration = read_u32_be(&payload[16..20]) as f64;
                        if timescale > 0.0 && duration > 0.0 {
                            meta.duration_sec = Some(duration / timescale);
                        }
                    } else if version == 1 && payload.len() >= 32 {
                        let timescale = read_u32_be(&payload[20..24]) as f64;
                        let duration = read_u64_be(&payload[24..32]) as f64;
                        if timescale > 0.0 && duration > 0.0 {
                            meta.duration_sec = Some(duration / timescale);
                        }
                    }
                }
            }
            b"trak" => parse_trak(payload, &mut meta),
            _ => {}
        }
    }
    meta
}

fn parse_trak(trak: &[u8], meta: &mut IsoBmffMeta) {
    let mut tkhd_dims: Option<(u32, u32)> = None;
    let mut handler: Option<[u8; 4]> = None;
    let mut mdhd_timescale: Option<u32> = None;
    let mut mdhd_duration: Option<u64> = None;
    let mut stsd_codec: Option<String> = None;
    let mut stsd_dims: Option<(u32, u32)> = None;
    let mut stts_samples: Option<(u64, u64)> = None;

    for (kind, payload) in iter_boxes(trak) {
        match &kind {
            b"tkhd" => {
                if payload.len() >= 84 {
                    let version = payload[0];
                    let off = if version == 1 { 88 } else { 76 };
                    if payload.len() >= off + 8 {
                        let w = read_u32_be(&payload[off..off + 4]) >> 16;
                        let h = read_u32_be(&payload[off + 4..off + 8]) >> 16;
                        if w > 0 && h > 0 {
                            tkhd_dims = Some((w, h));
                        }
                    }
                }
            }
            b"mdia" => {
                for (mk, mp) in iter_boxes(payload) {
                    match &mk {
                        b"mdhd" => {
                            if mp.len() >= 20 {
                                let version = mp[0];
                                if version == 0 && mp.len() >= 20 {
                                    mdhd_timescale = Some(read_u32_be(&mp[12..16]));
                                    mdhd_duration = Some(read_u32_be(&mp[16..20]) as u64);
                                } else if version == 1 && mp.len() >= 32 {
                                    mdhd_timescale = Some(read_u32_be(&mp[20..24]));
                                    mdhd_duration = Some(read_u64_be(&mp[24..32]));
                                }
                            }
                        }
                        b"hdlr" => {
                            if mp.len() >= 12 {
                                let mut h = [0u8; 4];
                                h.copy_from_slice(&mp[8..12]);
                                handler = Some(h);
                            }
                        }
                        b"minf" => {
                            for (ik, ip) in iter_boxes(mp) {
                                if &ik == b"stbl" {
                                    for (sk, sp) in iter_boxes(ip) {
                                        if &sk == b"stsd" && sp.len() >= 16 {
                                            let entries = &sp[8..];
                                            if let Some((fourcc, ep)) =
                                                iter_boxes(entries).into_iter().next()
                                            {
                                                stsd_codec = Some(map_fourcc(&fourcc));
                                                if ep.len() >= 32 {
                                                    let w = read_u16_be(&ep[24..26]) as u32;
                                                    let h = read_u16_be(&ep[26..28]) as u32;
                                                    if w > 0 && h > 0 {
                                                        stsd_dims = Some((w, h));
                                                    }
                                                }
                                            }
                                        } else if &sk == b"stts" && sp.len() >= 8 {
                                            let count = read_u32_be(&sp[4..8]) as usize;
                                            let mut total_cnt = 0u64;
                                            let mut total_delta = 0u64;
                                            for i in 0..count {
                                                let base = 8 + i * 8;
                                                if base + 8 > sp.len() {
                                                    break;
                                                }
                                                let sc = read_u32_be(&sp[base..base + 4]) as u64;
                                                let sd =
                                                    read_u32_be(&sp[base + 4..base + 8]) as u64;
                                                total_cnt = total_cnt.saturating_add(sc);
                                                total_delta =
                                                    total_delta.saturating_add(sc.saturating_mul(sd));
                                            }
                                            if total_cnt > 0 && total_delta > 0 {
                                                stts_samples = Some((total_cnt, total_delta));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    match handler {
        Some(h) if &h == b"vide" => {
            if meta.width.is_none()
                && let Some((w, h)) = stsd_dims.or(tkhd_dims)
            {
                meta.width = Some(w);
                meta.height = Some(h);
            }
            if meta.codec.is_none() {
                meta.codec = stsd_codec;
            }
            if let (Some(ts), Some((cnt, delta))) = (mdhd_timescale, stts_samples)
                && ts > 0
                && delta > 0
            {
                let track_dur = delta as f64 / ts as f64;
                if meta.duration_sec.is_none() && track_dur > 0.0 {
                    meta.duration_sec = Some(track_dur);
                }
                if meta.fps.is_none() && track_dur > 0.0 {
                    meta.fps = Some(cnt as f64 / track_dur);
                }
                if meta.nb_frames.is_none() {
                    meta.nb_frames = Some(cnt);
                }
            } else if let (Some(ts), Some(dur)) = (mdhd_timescale, mdhd_duration)
                && ts > 0
                && dur > 0
                && meta.duration_sec.is_none()
            {
                meta.duration_sec = Some(dur as f64 / ts as f64);
            }
        }
        Some(h) if &h == b"soun" => {
            meta.has_audio = true;
        }
        _ => {}
    }
}

fn map_fourcc(code: &[u8; 4]) -> String {
    match code {
        b"avc1" | b"avc3" => "h264".to_string(),
        b"hvc1" | b"hev1" => "hevc".to_string(),
        b"vp09" => "vp9".to_string(),
        b"av01" => "av1".to_string(),
        b"apch" | b"apcn" | b"apcs" | b"apco" | b"ap4h" => "prores".to_string(),
        b"mp4v" => "mpeg4".to_string(),
        _ => String::from_utf8_lossy(code).trim().to_ascii_lowercase(),
    }
}

fn parse_image_dimensions(path: &Path) -> Option<(u32, u32, String)> {
    let mut f = File::open(path).ok()?;
    let mut buf = [0u8; 64 * 1024];
    let n = f.read(&mut buf).ok()?;
    let data = &buf[..n];
    if data.len() >= 24 && &data[0..8] == b"\x89PNG\r\n\x1a\n" && &data[12..16] == b"IHDR" {
        return Some((
            read_u32_be(&data[16..20]),
            read_u32_be(&data[20..24]),
            "PNG".to_string(),
        ));
    }
    if data.len() >= 4 && data[0] == 0xFF && data[1] == 0xD8 {
        let mut i = 2usize;
        while i + 4 < data.len() {
            if data[i] != 0xFF {
                i += 1;
                continue;
            }
            let marker = data[i + 1];
            if marker == 0xD9 || marker == 0xDA {
                break;
            }
            if matches!(
                marker,
                0xC0 | 0xC1
                    | 0xC2
                    | 0xC3
                    | 0xC5
                    | 0xC6
                    | 0xC7
                    | 0xC9
                    | 0xCA
                    | 0xCB
                    | 0xCD
                    | 0xCE
                    | 0xCF
            ) {
                if i + 9 < data.len() {
                    let h = read_u16_be(&data[i + 5..i + 7]) as u32;
                    let w = read_u16_be(&data[i + 7..i + 9]) as u32;
                    return Some((w, h, "JPEG".to_string()));
                }
                break;
            }
            let seg_len = read_u16_be(&data[i + 2..i + 4]) as usize;
            if seg_len < 2 {
                break;
            }
            i += 2 + seg_len;
        }
    }
    if data.len() >= 30
        && &data[0..4] == b"RIFF"
        && &data[8..12] == b"WEBP"
        && &data[12..16] == b"VP8X"
    {
        let w = 1 + (data[24] as u32 | ((data[25] as u32) << 8) | ((data[26] as u32) << 16));
        let h = 1 + (data[27] as u32 | ((data[28] as u32) << 8) | ((data[29] as u32) << 16));
        return Some((w, h, "WEBP".to_string()));
    }
    None
}

#[derive(Deserialize)]
struct FfprobeOut {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    format: Option<FfprobeFormat>,
}

#[derive(Deserialize)]
struct FfprobeStream {
    codec_type: Option<String>,
    codec_name: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    r_frame_rate: Option<String>,
    nb_frames: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
}

fn parse_rate(rate: &str) -> Option<f64> {
    let mut parts = rate.split('/');
    let num: f64 = parts.next()?.trim().parse().ok()?;
    let den: f64 = parts.next().unwrap_or("1").trim().parse().ok()?;
    if den > 0.0 && num > 0.0 {
        Some((num / den * 1000.0).round() / 1000.0)
    } else {
        None
    }
}

fn probe_via_ffprobe(path: &Path, ffprobe_bin: &Path) -> Option<MediaInfo> {
    let out = Command::new(ffprobe_bin)
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,codec_name,r_frame_rate,nb_frames:format=duration",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let parsed: FfprobeOut = serde_json::from_slice(&out.stdout).ok()?;
    let mut info = MediaInfo::default();
    let mut has_audio = false;
    for s in parsed.streams {
        match s.codec_type.as_deref() {
            Some("video") if info.width.is_none() => {
                info.width = s.width;
                info.height = s.height;
                info.codec = s.codec_name;
                info.fps = s.r_frame_rate.as_deref().and_then(parse_rate);
                info.nb_frames = s.nb_frames.as_deref().and_then(|v| v.parse().ok());
            }
            Some("audio") => has_audio = true,
            _ => {}
        }
    }
    info.has_audio = Some(has_audio);
    if let Some(dur) = parsed
        .format
        .and_then(|f| f.duration)
        .and_then(|d| d.parse::<f64>().ok())
    {
        info.duration_sec = Some((dur * 100.0).round() / 100.0);
    }
    Some(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calc_4k_landscape_and_portrait() {
        assert_eq!(calc_4k_dimensions(1344, 768), (3780, 2160));
        assert_eq!(calc_4k_dimensions(1920, 1080), (3840, 2160));
        assert_eq!(calc_4k_dimensions(720, 1280), (2160, 3840));
        assert_eq!(calc_4k_dimensions(422, 232), (3840, 2112));
    }

    #[test]
    fn parse_rate_works() {
        assert_eq!(parse_rate("24000/1001"), Some(23.976));
        assert_eq!(parse_rate("30/1"), Some(30.0));
        assert_eq!(parse_rate("0/0"), None);
    }

    #[test]
    fn format_size_works() {
        assert_eq!(format_size(512), "512 B");
        assert_eq!(format_size(2048), "2.0 KB");
        assert_eq!(format_size(3 * 1024 * 1024), "3.0 MB");
    }
}
