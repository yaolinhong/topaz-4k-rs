use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use tokio::net::TcpListener;
use topaz_4k_rs::discover::WorkspaceDirs;
use topaz_4k_rs::probe::probe_media;
use topaz_4k_rs::server::{AppState, build_router};

fn temp_workspace(tag: &str) -> PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("topaz_4k_rs_test_{tag}_{ts}"));
    std::fs::create_dir_all(dir.join("testdata")).unwrap();
    dir
}

/// Minimal synthetic MP4 with ftyp + mdat (first!) + moov (at EOF) to test non-faststart seek.
fn build_synthetic_mp4() -> Vec<u8> {
    fn make_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let len = (8 + payload.len()) as u32;
        let mut v = Vec::with_capacity(len as usize);
        v.extend_from_slice(&len.to_be_bytes());
        v.extend_from_slice(kind);
        v.extend_from_slice(payload);
        v
    }

    let ftyp = make_box(b"ftyp", b"isom\0\0\x02\0isommp41");

    let mut mvhd_payload = vec![0u8; 100];
    mvhd_payload[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mvhd_payload[16..20].copy_from_slice(&15080u32.to_be_bytes());
    let mvhd = make_box(b"mvhd", &mvhd_payload);

    let mut tkhd_payload = vec![0u8; 84];
    tkhd_payload[76..80].copy_from_slice(&(1344u32 << 16).to_be_bytes());
    tkhd_payload[80..84].copy_from_slice(&(768u32 << 16).to_be_bytes());
    let tkhd = make_box(b"tkhd", &tkhd_payload);

    let mut mdhd_payload = vec![0u8; 24];
    mdhd_payload[12..16].copy_from_slice(&24000u32.to_be_bytes());
    mdhd_payload[16..20].copy_from_slice(&362000u32.to_be_bytes());
    let mdhd = make_box(b"mdhd", &mdhd_payload);

    let mut hdlr_payload = vec![0u8; 24];
    hdlr_payload[8..12].copy_from_slice(b"vide");
    let hdlr = make_box(b"hdlr", &hdlr_payload);

    let mut avc1_payload = vec![0u8; 32];
    avc1_payload[24..26].copy_from_slice(&1344u16.to_be_bytes());
    avc1_payload[26..28].copy_from_slice(&768u16.to_be_bytes());
    let avc1 = make_box(b"avc1", &avc1_payload);
    let mut stsd_payload = vec![0u8; 8];
    stsd_payload[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsd_payload.extend_from_slice(&avc1);
    let stsd = make_box(b"stsd", &stsd_payload);

    let mut stts_payload = vec![0u8; 16];
    stts_payload[4..8].copy_from_slice(&1u32.to_be_bytes());
    stts_payload[8..12].copy_from_slice(&362u32.to_be_bytes());
    stts_payload[12..16].copy_from_slice(&1000u32.to_be_bytes());
    let stts = make_box(b"stts", &stts_payload);

    let mut stbl_payload = Vec::new();
    stbl_payload.extend_from_slice(&stsd);
    stbl_payload.extend_from_slice(&stts);
    let stbl = make_box(b"stbl", &stbl_payload);
    let minf = make_box(b"minf", &stbl);

    let mut mdia_payload = Vec::new();
    mdia_payload.extend_from_slice(&mdhd);
    mdia_payload.extend_from_slice(&hdlr);
    mdia_payload.extend_from_slice(&minf);
    let mdia = make_box(b"mdia", &mdia_payload);

    let mut vtrak_payload = Vec::new();
    vtrak_payload.extend_from_slice(&tkhd);
    vtrak_payload.extend_from_slice(&mdia);
    let vtrak = make_box(b"trak", &vtrak_payload);

    let mut ahdlr_payload = vec![0u8; 24];
    ahdlr_payload[8..12].copy_from_slice(b"soun");
    let ahdlr = make_box(b"hdlr", &ahdlr_payload);
    let amdia = make_box(b"mdia", &ahdlr);
    let atrak = make_box(b"trak", &amdia);

    let mut moov_payload = Vec::new();
    moov_payload.extend_from_slice(&mvhd);
    moov_payload.extend_from_slice(&vtrak);
    moov_payload.extend_from_slice(&atrak);
    let moov = make_box(b"moov", &moov_payload);

    let mdat = make_box(b"mdat", &[0xAAu8; 2048]);

    let mut mp4 = Vec::new();
    mp4.extend_from_slice(&ftyp);
    mp4.extend_from_slice(&mdat);
    mp4.extend_from_slice(&moov);
    mp4
}

#[test]
fn zero_subprocess_mp4_probe_parses_moov_at_eof() {
    let dir = temp_workspace("mp4probe");
    let p = dir.join("testdata").join("sample.mp4");
    std::fs::write(&p, build_synthetic_mp4()).unwrap();

    let info = probe_media(&p, None);
    assert_eq!(info.width, Some(1344));
    assert_eq!(info.height, Some(768));
    assert_eq!(info.resolution.as_deref(), Some("1344x768"));
    assert_eq!(info.codec.as_deref(), Some("h264"));
    assert_eq!(info.duration_sec, Some(15.08));
    assert_eq!(info.nb_frames, Some(362));
    assert_eq!(info.fps, Some(24.0));
    assert_eq!(info.has_audio, Some(true));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn http_endpoints_upload_preview_range_and_security() {
    let dir = temp_workspace("http");
    let dirs = WorkspaceDirs::from_root(dir.clone());
    let state = AppState::new(dirs, 4, Some(2), String::new());
    let app = build_router(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Healthz
    let (status, body) = raw_http(addr, "GET", "/healthz", &[], &[]).await;
    assert_eq!(status, 200);
    let hz: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(hz["ok"], json!(true));

    // Info
    let (status, body) = raw_http(addr, "GET", "/api/info", &[], &[]).await;
    assert_eq!(status, 200);
    let info: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(info["ok"], json!(true));
    assert_eq!(info["engine"], json!("topaz-4k-rs"));
    assert_eq!(info["recommended_shards"], json!(2));

    // Streaming upload with Chinese filename
    let mp4_bytes = build_synthetic_mp4();
    let (status, body) = raw_http(
        addr,
        "POST",
        "/api/upload?filename=%E5%88%86%E9%95%9C01%20%E5%91%86%E7%8C%AB.mp4",
        &[],
        &mp4_bytes,
    )
    .await;
    assert_eq!(status, 200);
    let up: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(up["ok"], json!(true));
    assert_eq!(up["size"], json!(mp4_bytes.len()));
    let rel_path = up["path"].as_str().unwrap().to_string();

    // Preview 4K command (1344x768 -> 3780x2160) with Colab NVENC codec
    let preview_req = serde_json::to_vec(&json!({
        "product": "video",
        "inputs": [rel_path],
        "params": { "preset": "4k", "model": "proteus", "device": 0, "codec": "h264_nvenc", "quality": 16 }
    }))
    .unwrap();
    let (status, body) = raw_http(
        addr,
        "POST",
        "/api/preview",
        &[("Content-Type", "application/json")],
        &preview_req,
    )
    .await;
    assert_eq!(status, 200);
    let prev: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(prev["ok"], json!(true));
    let cmd_str = prev["command_str"].as_str().unwrap();
    assert!(
        cmd_str.contains("tvai_up=model=prob-4:scale=0:w=3780:h=2160:device=0"),
        "unexpected cmd: {cmd_str}"
    );
    assert!(
        cmd_str.contains("-c:v h264_nvenc -preset p4 -rc vbr -cq 16"),
        "unexpected codec args: {cmd_str}"
    );

    // HTTP 206 Partial Content streaming
    let encoded = up["path"].as_str().unwrap().replace('/', "%2F");
    let media_url = format!("/api/media?path={}", percent_encode(&encoded));
    let (status, body) = raw_http(addr, "GET", &media_url, &[("Range", "bytes=16-115")], &[]).await;
    assert_eq!(status, 206);
    assert_eq!(body.len(), 100);
    assert_eq!(&body[..], &mp4_bytes[16..116]);

    // Path traversal blocked
    let (status, _) = raw_http(addr, "GET", "/api/media?path=../../etc/passwd", &[], &[]).await;
    assert_eq!(status, 403);

    // Unknown job returns 404
    let (status, _) = raw_http(addr, "GET", "/api/jobs/nonexistent", &[], &[]).await;
    assert_eq!(status, 404);

    let _ = std::fs::remove_dir_all(&dir);
}

fn percent_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(*b, b'-' | b'_' | b'.' | b'~' | b'%') {
            out.push(*b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

async fn raw_http(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> (u16, Vec<u8>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if !body.is_empty() {
        req.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).await.unwrap();
    if !body.is_empty() {
        stream.write_all(body).await.unwrap();
    }
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await.unwrap();
    let split = resp
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("valid http response");
    let head = String::from_utf8_lossy(&resp[..split]);
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, resp[split + 4..].to_vec())
}
