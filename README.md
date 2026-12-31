# topaz-4k-rs (`topaz-4k`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yaolinhong/topaz-4k-rs/blob/main/colab/Topaz_4K_Colab.ipynb)

单二进制 Rust Topaz Video AI 4K 增强工作台与 CLI。直接驱动原生 Topaz Video AI 内核（无普通 FFmpeg 缩放兜底），支持 **Google Colab GPU（T4 / L4 / A100）**、**Linux Docker**、**Windows** 与 **macOS**。

## 为什么重写为单一 Rust 仓库

此前方案分散在 Python Web 服务（`topyaz`）、独立 CLI（`topaz-cli-rs`）与手工脚本中，存在冷启动慢、内存占用高、大视频全量缓存在内存、缺少真 HTTP `206` 拖拽播放、单视频串行处理等问题。本仓库统一收口为单个 `~1.5 MB` 原生可执行文件 `topaz-4k`：

- **同一二进制，Web + CLI 双模式**：`serve`（内嵌极简一键 4K 前端）、`upscale`（命令行一键 4K）、`probe`（零进程 MP4 头探测）、`doctor`（硬件/内核/模型/授权体检）。
- **自适应硬件配置**：
  - **Google Colab / Linux GPU（显存 >= 4GB，如 T4/L4/A100）**：自动启用 `device=0`（CUDA/TensorRT 推理）+ `h264_nvenc` 硬件编码 + `shards=1`，自动注入 `LD_LIBRARY_PATH`，直连海外模型源秒拉 4K 权重。
  - **CPU 主机（如 Windows 无高显存卡）**：自动启用 `shards=2` 分片并行 + 物理核 `OMP_NUM_THREADS` 隔离 + 无损 `concat` 拼接回贴原音轨。
  - **macOS**：自动启用 `device=0` + `hevc_videotoolbox`。
- **零全量内存加载**：64 KB 分块流式上传（上限 2 GB）+ 完整 HTTP `206 Partial Content` 分块拖拽播放 + 启动时缓存内核与模型目录。

## 仓库目录结构

```text
topaz-4k-rs/
├── src/
│   ├── main.rs            # 统一入口：serve / upscale / probe / doctor
│   ├── discover.rs        # 全平台 Topaz 内核、NVIDIA GPU、LD_LIBRARY_PATH 与 auth.tpz 探测
│   ├── probe.rs           # 零进程 MP4/MOV/PNG/JPEG/WebP 头解析 + 关键帧探测 + 缓存
│   ├── command.rs         # 原生 tvai_up/tvai_stb/tvai_fi 滤镜、4K 等比计算与无损拼接命令
│   ├── engine.rs          # Tokio 异步分片并行调度池、实时进度/ETA 聚合与进程树取消
│   ├── server.rs          # Axum 0.8 流式 HTTP 服务（2 GB 上传 + HTTP 206 Range）
│   └── web_ui.html        # 内嵌极简一键 4K Web 界面
├── colab/
│   └── Topaz_4K_Colab.ipynb  # Google Colab 一键部署与公网 HTTPS 入口 Notebook
├── scripts/
│   └── colab_setup.sh        # Colab / Ubuntu GPU 幂等一键安装脚本
├── .github/workflows/
│   ├── ci.yml                # 零警告测试、Clippy 与 Colab 脚本校验
│   └── release.yml           # 打 tag 自动发布 Linux / Windows / macOS 三端单二进制
├── Dockerfile                # 多阶段纯 Rust 极简镜像（零 Python）
└── docker-compose.yml        # Linux / WSL2 GPU 容器编排
```

## 快速部署到 Google Colab（推荐）

1. 将本仓库推送至 GitHub（首次打一个 `v0.3.0` tag 后，GitHub Actions 会自动发布 `topaz-4k-linux-x86_64` 供 Colab 2 秒免编译直下）。
2. 在 Google Colab 打开 [colab/Topaz_4K_Colab.ipynb](colab/Topaz_4K_Colab.ipynb)，菜单栏切换到 **GPU 运行时（T4 / L4 / A100）**。
3. 顺序执行 Cell 1–4：
   - **Cell 1**：检查 GPU 并挂载 Google Drive（自动缓存 1.97 GB `.deb` 安装包、4K 模型权重与输出视频）。
   - **Cell 2**：运行 `scripts/colab_setup.sh` 安装 Topaz Video AI Linux 内核与 `topaz-4k` 单二进制。
   - **Cell 3（可选）**：上传正版 `auth.tpz` 去水印，预拉 `prob-4` 4K 模型权重到 Drive。
   - **Cell 4**：启动 `topaz-4k serve --port 9878` 并通过 `cloudflared` 打印免登录公网 `https://*.trycloudflare.com` 访问页。
   - **Cell 5（可选）**：直接在 Notebook 格子里跑 `topaz-4k upscale` 批量处理 Drive 视频。

## 其他运行方式

### 1. Docker（Linux / WSL2 NVIDIA GPU）

将官方 Topaz Video AI Linux 安装包保存为仓库根目录的 `topaz-video.deb`，执行：

```bash
docker compose up -d --build
```

### 2. 本地命令行与 Web 服务（Linux / macOS / Windows）

```bash
# 环境体检（查看 GPU、Topaz 内核、模型数与授权状态）
topaz-4k doctor

# 启动极简 4K Web 工作台
topaz-4k serve --host 0.0.0.0 --port 9878

# 命令行一键 4K 超分
topaz-4k upscale input.mp4 -o output_4k.mp4 --preset 4k --model prob-4

# 零进程探测视频元数据
topaz-4k probe input.mp4 --json
```

### 3. 从源码构建与测试

```bash
# 零警告单元 + 集成测试
RUSTFLAGS="-D warnings" cargo test

# 构建当前平台发布版
cargo build --release

# macOS 交叉编译 Windows x86_64 单二进制
cargo build --release --target x86_64-pc-windows-gnu
```

## HTTP API 速查

| 接口 | 方法 | 说明 |
| --- | --- | --- |
| `/` | `GET` | 极简一键 4K Web 界面 |
| `/healthz` | `GET` | 健康检查 |
| `/api/info` | `GET` | 硬件画像、GPU、Topaz 内核与模型信息（`?refresh=1` 刷新缓存） |
| `/api/upload?filename=...` | `POST` | 流式上传原始二进制视频（上限 2 GB） |
| `/api/preview` | `POST` | 预览实际生成的原生 `ffmpeg` 命令与分片数 |
| `/api/run` | `POST` | 提交单视频/批量 4K 增强任务（支持 `shards: "auto" \| 1..8`） |
| `/api/jobs` / `/api/jobs/{id}` | `GET` | 查询任务列表或单任务实时进度、ETA 与产物 |
| `/api/jobs/{id}/cancel` | `POST` | 立即终止所有活跃子进程并清理临时分片 |
| `/api/media?path=...` | `GET` | 流式播放（完整支持 HTTP `206 Partial Content`）或 `?download=1` 下载 |

## 实测性能基线（替换旧 Python 服务，`bigyao` Win11）

| 指标 | 旧 Python 版 | 新 Rust 版 `topaz-4k` | 提升 |
| --- | --- | --- | --- |
| 部署体积 | ~120+ MB（`.venv`） | **`1.65 MB`** 单二进制 | 缩小 **70x+** |
| 常驻内存（Private / WS） | `26.0 MB` / `37.48 MB` | **`1.73 MB`** / **`5.72 MB`** | 降低 **15x** / **6.5x** |
| `/api/info` 延迟中位数 | `1,445.1 ms` | **`11.7 ms`**（含 RTT） | 提速 **123x** |
| 单视频 6s CPU 超分 | `106.30 s`（单进程） | **`90.26 s`**（2 路分片并行） | 提速 **1.18x** |
| 帧精确度（2 路分片拼接） | — | `161 帧 → 161 帧`（HTTP `206` 验证通过） | 零丢帧 |

## 物理与授权边界

- **原生内核零兜底**：不提供普通缩放伪造 4K；若目标环境未安装原生 Topaz Video AI，接口明确返回前置条件失败。
- **授权去水印**：Linux / Colab 环境未挂载 `auth.tpz` 时仍可完整测试出片，但画面带官方试用标记；将 `auth.tpz` 放入 `/auth/auth.tpz` 或 Google Drive 的 `topaz-4k/auth/auth.tpz` 即可无水印出片。
