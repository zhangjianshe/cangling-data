# cangling-data

苍灵高分系列卫星（GF-1 / GF-2 / GF-6 / GF-7 等 L1A 级原始景包）**GPU 加速单景预处理与多机并行 Worker 引擎**。

## 核心能力

- **原始包免手工解包解析**：支持直接输入解压目录或 `.tar.gz` / `.tgz` / `.tar` 原始景包，自动配对全色（`PAN`）与多光谱（`MSS/MUX/WFV`）TIFF、`.rpb` / `_rpc.txt` 有理多项式系数及 CRESDA 标准 `.xml` 元数据。
- **参考底图自动位置精校准（Auto-Coregistration）**：基于 Sobel 梯度不变特征 + 网格归一化互相关亚像素峰值拟合 + RANSAC 粗差剔除，自动求解 6 参数 RPC 像方仿射补偿，将高分原生 15～50m 无控偏移校准至 **1～2 像素以内**。
- **`wgpu` GPU 计算着色器加速 + `rayon` 多核自动兜底**：在 GPU 显存内按 Halo 分块将 **DEM 三维高程采样 + RPC00B 20 项三次有理函数变换 + 4×4 双三次卷积重采样 + 近红外补偿全色锐化融合** 融合为单次核函数执行（支持 NVIDIA / AMD / 国产 Vulkan GPU，无 GPU 自动切换多核 CPU）。
- **暗目标去灰雾（Auto-DOS）与双轨产物**：同时输出保留 `UInt16` 4 波段定量精度的 `analytic_cog.tif`、通透自然真彩色的 `visual_cog.tif`、去黑边透明 `quicklook.webp` 以及可直接入库 `cangling-catalog` 的 `stac_item.json` 与 `preprocess_report.json`。
- **单机 CLI + 多机分布式 Worker 双模式**：既可由 `cangling-catalog` 在入库阶段本地调用（`--json-progress` 实时汇报进度），也可在多台机器上启动 `cangling-data worker` 并行抢占处理。

## 快速上手

```bash
# 1. 查看当前机器可用的 GPU 加速设备与 CPU 线程
cargo run --release -- devices

# 2. 生成一景带地形起伏、模拟 RPC 位置偏移与大气灰雾的仿真 GF-2 L1A 原始包 + DEM + 参考底图
cargo run --release -- gen-sample --output-dir ./tmp/sample-gf2

# 3. 执行 GPU 加速预处理（自动配准 + RPC+DEM 正射 + PAN/MSS 融合 + 去雾增强 + COG 输出）
cargo run --release -- run \
  --input ./tmp/sample-gf2/GF2_PMS1_E113.65_N34.78_20261215_L1A0001.tar.gz \
  --dem ./tmp/sample-gf2/dem_srtm30.tif \
  --ref-raster ./tmp/sample-gf2/ref_dom.tif \
  --output-dir ./tmp/sample-gf2/out \
  --device auto \
  --json-progress
```

## 环境变量支持（适合 Docker / systemd / K8s 多机部署）

`cangling-data` 所有子命令与参数均支持通过环境变量注入；在不传子命令直接执行 `cangling-data` 时，还会根据 `GF_MODE` 或 `GF_COORDINATOR_URL` / `GF_INPUT` 自动进入 `worker` 或 `run` 模式：

```bash
# 纯环境变量启动常驻 GPU Worker 节点（无需命令行参数）
GF_COORDINATOR_URL="http://192.168.3.121:7605/api/v1/ingest/gf-preproc" \
GF_WORKER_AUTH_TOKEN="your-write-token" \
GF_WORKER_ID="gpu-node-01" \
GF_COMPUTE_DEVICE="auto" \
GF_COG_COMPRESS="zstd" \
cangling-data
```

| 环境变量（同时兼容 `CANGLING_GF_*` 前缀） | 对应 CLI 参数 | 默认值 / 说明 |
| --- | --- | --- |
| `GF_MODE` | `--mode` | `worker` \| `run` \| `devices` \| `probe` \| `gen-sample`（未设时若存在 `GF_COORDINATOR_URL` 自动进入 `worker`） |
| `GF_COORDINATOR_URL` | `--coordinator-url` | 编目中心地址或流水线只读 Worker URL（如 `http://host:7605/api/v1/ingest/gf-preproc`） |
| `GF_WORKER_AUTH_TOKEN` | `--auth-token` | Worker 鉴权 Bearer Token（亦兼容 `CATALOG_AUTH_TOKEN`） |
| `GF_WORKER_ID` | `--worker-id` | `<hostname>-<uuid8>` |
| `GF_WORKER_DIR` | `--work-dir` | `/tmp/cangling-data-worker` |
| `GF_POLL_INTERVAL_MS` | `--poll-interval-ms` | `2000`（空闲轮询间隔毫秒） |
| `GF_WORKER_ONCE` | `--once` | `false`（设为 `true` 时处理单任务后退出） |
| `GF_INPUT` | `-i, --input` | 输入原始景目录、`.tar.gz`/`.zip` 压缩包，或 `s3://<bucket>/<key_or_prefix>` |
| `GF_OUTPUT_DIR` | `-o, --output-dir` | 预处理产物输出目录（本地路径或 `s3://<bucket>/<prefix>`） |
| `CANGLING_BASE_DATA_DIR` | `--base-data-dir` | 外部基础空间数据卷路径（兼容别名 `GF_BASE_DATA_DIR`，容器内默认 `/cangling-base-data`，自动发现 `dem/`、`geoid/` 与 `ref/`） |
| `GF_DEFAULT_DEM` | `--dem` / `--default-dem` | 覆盖单幅 DEM 高程 GeoTIFF/VRT 路径（本地路径或 `s3://<bucket>/<key>`；未指定时自动从 `CANGLING_BASE_DATA_DIR` 按景 `bbox` 优选） |
| `GF_DEFAULT_REF_RASTER` | `--ref-raster` / `--default-ref-raster` | 覆盖参考正射底图 DOM GeoTIFF/VRT 路径（本地路径或 `s3://<bucket>/<key>`；未指定时自动从 `CANGLING_BASE_DATA_DIR/ref` 匹配重叠度与最优分辨率底图） |
| `GF_COMPUTE_DEVICE` | `--device` | `auto` \| `gpu` \| `cpu` |
| `GF_PAN_SHARPEN` | `--pan-sharpen` | `gram-schmidt` \| `brovey` \| `none` |
| `GF_RADIOMETRIC` | `--radiometric` | `auto-dos` \| `linear-percentile` \| `none` |
| `GF_COG_COMPRESS` | `--cog-compress` | `zstd` \| `lzw` \| `deflate` |
| `GF_TARGET_CRS` | `--target-crs` | `EPSG:4490`（默认 CGCS2000，支持 `CGCS2000_GK3` / `CGCS2000_GK6` / `EPSG:4326` / `WGS84_UTM` / `EPSG:3857` / `EPSG:<code>`） |
| `GF_TARGET_GSD` | `--target-gsd` | 覆盖输出空间分辨率（米） |
| `GF_TILE_SIZE` | `--tile-size` | `2048`（分块像素尺寸） |
| `GF_NO_VISUAL_COG` | `--no-visual-cog` | `false` |
| `GF_SKIP_EXISTING` | `--skip-existing` | `false`（批处理模式下跳过已完成的景目录） |
| `GF_FAIL_FAST` | `--fail-fast` | `false`（批处理模式下遇首景失败立即中止） |
| `GF_JSON_PROGRESS` | `--json-progress` | `false` |
| `GF_LOG_LEVEL` | `--log-level` | 日志级别（兼容 `RUST_LOG`） |

### K3s / 工作流引擎 `cangling-broker` 进度上报环境变量

当在 K3s 中以一次性容器任务启动 `cangling-data` 时，只要注入以下环境变量，程序会自动通过 gRPC（`dispatcher.v1.MessageQueue/AcceptMessages`）连接 `cangling-broker`，按与 `cangling-ai` / `ImageBotEngine` 一致的格式实时上报 `node_begin`、`step_begin`、`step_progress`、`node_progress`、`step_end`、`output`、`node_end` 进度事件；未配置时自动静默跳过、零额外开销：

| 环境变量 | 兼容别名 | 说明 |
| --- | --- | --- |
| `CL_BROKER_ADDR` | `KAFKA_SERVER_IP_PORT`、`CL_BROKER_URL` | `cangling-broker` gRPC 地址（如 `cangling-broker:7500`） |
| `CL_BROKER_TOPIC` | `KAFKA_TOPIC` | 进度上报目标 Topic（与地址同时非空时自动启用） |
| `CL_BROKER_TASK_ID` | `KAFKA_TASK_ID` | 当前工作流任务 ID |
| `CL_BROKER_AUTH_TOKEN` | `CANGLING_BROKER_TOKEN` | 可选，gRPC Bearer 鉴权 Token |
| `CL_BROKER_CLIENT_HOST` | `HOSTNAME` | 可选，客户端主机名标识 |
| `CL_BROKER_NODE_TITLE` | `NODE_TITLE` | 可选，节点显示名称（默认「苍灵空间数据预处理」） |
| `NODE_OUTPUT` | — | 可选，任务结束时将输出变量同步写入 `<NODE_OUTPUT>/output.json` |

### S3 / MinIO 对象存储直连支持（`S3_*`）

当输入或输出使用 `s3://<bucket>/<key_or_prefix>` 时（例如 `-o s3://cangling-imagery/processed/job-001/`），`cangling-data` 会自动在容器本地临时目录完成高速 COG 构建，并支持 16 MiB 分片流式上传至 S3，同时将最终的 `s3://...` 产物 URI 上报至 `cangling-broker` 与 `<NODE_OUTPUT>/output.json`：

```bash
S3_ENDPOINT="http://minio:9000" \
S3_ACCESS_KEY="your-access-key" \
S3_SECRET_KEY="your-secret-key" \
S3_REGION="cn-north-1" \
GF_INPUT="s3://cangling-imagery/raw/GF2_PMS1_001.tar.gz" \
GF_OUTPUT_DIR="s3://cangling-imagery/processed/GF2_PMS1_001" \
cangling-data
```

| 环境变量 | 兼容别名 | 默认值 / 说明 |
| --- | --- | --- |
| `S3_ENDPOINT` | `AWS_ENDPOINT_URL` | S3 / MinIO 服务端地址（如 `http://minio:9000`） |
| `S3_ACCESS_KEY` | `S3_ACCESS_KEY_ID`、`AWS_ACCESS_KEY_ID` | S3 Access Key |
| `S3_SECRET_KEY` | `S3_SECRET_ACCESS_KEY`、`AWS_SECRET_ACCESS_KEY` | S3 Secret Key |
| `S3_REGION` | `AWS_REGION`、`AWS_DEFAULT_REGION` | 默认 `us-east-1` |
| `S3_BUCKET` | — | 可选默认桶名（设置后支持 `s3:///prefix` 简写） |
| `S3_PATH_STYLE` | `S3_FORCE_PATH_STYLE` | 默认 `true`（适配 MinIO / RustFS / Ceph） |
| `S3_SESSION_TOKEN` | `AWS_SESSION_TOKEN` | 可选 STS 临时会话凭证 |
| `S3_ALLOW_INSECURE` | `S3_INSECURE` | 默认 `false`（内网自签名 HTTPS 可设为 `true`） |

## Docker 与 GitHub Actions 自动构建（amd64 + arm64）

- 底座镜像复用多架构 `harbor.cangling.cn:22002/cangling/gdal-base:v4.2.37`（`linux/amd64` + `linux/arm64`），同时内置 Vulkan GPU 运行时与多核 CPU 自动兜底。
- 本地构建镜像：
  ```bash
  DOCKER_BUILDKIT=1 docker build -t harbor.cangling.cn:22002/cangling/cangling-data:latest .
  ```
- 使用 Docker 进行单景或目录批处理（挂载 GPU、外部基础数据卷 `cangling-base-data` 与业务数据卷）：
  ```bash
  docker run --rm --gpus all \
    -v /zjs/satway/cangling-base-data:/cangling-base-data:ro \
    -v /data:/data \
    harbor.cangling.cn:22002/cangling/cangling-data:latest run \
    -i /data/raw_batch \
    -o /data/out_batch \
    --target-crs EPSG:4490 \
    --skip-existing
  ```
- 一键发版（递增 patch 版本、运行 `fmt`/`clippy`/`test`/`build` 预检、打 `vX.Y.Z` Tag 并推送触发 CI）：
  ```bash
  ./release.sh
  ```
- 推送 `v*` Tag（或手动触发 [ci.yml](.github/workflows/ci.yml)）后，GitHub Actions 会在 `ubuntu-latest`（`amd64`）与 `ubuntu-24.04-arm`（`arm64`）原生并行编译并打包多架构镜像推送至 `harbor.cangling.cn:22002/cangling/cangling-data`；如需重新发布已有 Harbor 版本，可手动触发 [publish-images.yml](.github/workflows/publish-images.yml)。
