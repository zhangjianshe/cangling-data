# Cangling Data GF — 架构讨论与演进记录

## #001
- **时间**：2026-12-17
- **议题**：创建独立 GPU 加速高分系列原始影像（GF-1/2/6/7 L1A）单景预处理与分布式多节点 Worker 引擎 `cangling-data-gf`
- **核心结论/变更**：
  1. **工程职责与输入输出契约**：独立创建 `/zjs/satway/dev/cangling-data-gf`，支持直接输入解压目录或 `.tar.gz`/`.tgz`/`.tar` 原始 L1A 景包（自动配对 `*-MSS*`/`*-WFV*`/`*-MUX*` 与 `*-PAN*` 及其 `.rpb`/`.xml`），统一输出 `EPSG:4326` 16-bit `analytic_cog.tif`、8-bit 真彩色 `visual_cog.tif`、透明 `quicklook.webp`、符合 STAC 1.0+ 规范的 `stac_item.json` 及 `preprocess_report.json`。
  2. **几何精校正与自动位置校准**：完整实现 NITF RPC00B 90 参数正逆有理多项式投影与 6 参数像方仿射补偿；通过 `--ref-raster` 参考正射底图执行 Sobel 边缘梯度 + ZNCC 归一化互相关 + 二维抛物面亚像素峰值拟合 + RANSAC 剔除外点，将原始 L1A 约 `15–60 m` 轨道定位偏差自动校准至亚像素级（`< 1 px`）。
  3. **GPU (`wgpu` WGSL) + 多核 CPU (`rayon`) 双计算后端**：在 CPU 侧以 `f64` 预计算分块原点相对 `LONG_OFF/LAT_OFF` 差值消除 GPU `f32` 坐标精度损失，在 `@workgroup_size(16, 16, 1)` WGSL 计算着色器内融合完成 DEM 双线性高程采样、RPC 反投影、含有效掩膜保护的 $4\times 4$ Catmull-Rom 双三次重采样及 NIR 补偿 Gram-Schmidt / Brovey 全色锐化融合；在 `NVIDIA GeForce RTX 4060 Laptop GPU` 实测 1051 万采样点与 64 位 CPU 参考核平均绝对误差仅 `0.00446 DN`。
  4. **辐射去雾增强与分布式水平扩展**：基于全景 16-bit 有效像素直方图实现 Auto-DOS 暗目标瑞利散射去雾、鲁棒分位数拉伸、Gamma 与色彩饱和度平衡及轻量 USM 锐化；提供 `run --json-progress`（供 `cangling-catalog` 本地子进程入库调用）与无状态 `worker` 守护模式（支持多机多 GPU 节点并发拉取任务水平扩展）。


---

## #002
- **时间**：2026-12-17
- **议题**：基于 `~/data` 真实在轨卫星数据集（Sentinel-2B/2C、Landsat-9）的几何配准精度、全色融合保真度与亿级像素吞吐基准评测
- **核心结论/变更**：
  1. **投影栅格与单文件兼容扩展**：在 `src/rpc.rs` 与 `src/package.rs` 中新增 `RpcModel::from_georeferenced_dataset`（UTM → WGS84 二次 RPC00B 拟合 RMSE 仅 `1.60 mm`）及单文件 `.tif`/`.jp2` 直接接入支持。
  2. **跨星/跨时相/跨投影带自动校准实测**：在河南信阳 `28 km × 40 km` 真实含云条带上，以 9 天前、分辨率粗 3 倍（30m）、跨投影带（UTM 50N vs 49N）的真实 Landsat-9 影像为参考底图，成功将 `160 m ~ 523 m` 初始轨道偏差校准至 `6.62 m ~ 17.41 m`（折合参考底图 `0.22 ~ 0.58 px` 亚像素）；4 波段全色融合 ERGAS 从 `3.04` 降至 `1.82`（Brovey）/ `1.99`（Gram-Schmidt），PSNR 提升至 `42.01 dB`。
  3. **1.24 亿像素整景吞吐与抗云高光优化**：在 `11,145 × 11,147 × 4`（`4.97 亿` 16-bit 波段采样）整景测试中，RTX 4060 GPU 纯核吞吐达 `321.65 MPix/s`（为 32 线程 i9-14900HX `75.76 MPix/s` 的 `4.25×`），端到端生成 `538 MB` 分析 COG + `185 MB` 视觉 COG 总耗时 `32.4 s`（其中 93.4% 为 GDAL DEFLATE COG 压缩）；并针对含云影像在 `src/radiometric.rs` 中补充了 `P98.8 > 2.4 × P80` 抗云尾高光软肩部保护。


---

## #003
- **时间**：2026-12-17
- **议题**：切换 `COMPRESS=ZSTD`（兼容 `LZW`）并在 GPU 显存链式生成金字塔 Overview 后单次写出 COG
- **核心结论/变更**：
  1. **新增 `src/shaders/downsample.wgsl`**：实现 `downsample_u16_4ch`（自动剔除 `0` 无数据像素均值）与 `downsample_rgba8`（预乘 Alpha 加权均值）双 WGSL 计算核，在 GPU 显存内链式生成 `1/2 .. 1/32` 各级金字塔并免读盘直出 `quicklook.webp`。
  2. **无压缩暂存 + 单次 `ZSTD` `FORCE_USE_EXISTING` 写出**：消除临时暂存文件的二次 LZW 压缩与 CPU 金字塔重采样；在 `1.24 亿像素`（`11145 × 11147 × 4`）真实整景复测中，阶段 6 耗时从 `30.26 s` 降至 **`7.28 s`（提速 `4.16×`）**，整景端到端总耗时从 `32.40 s` 降至 **`8.64 s`（提速 `3.75×`）**，且 `analytic_cog.tif` 体积由 `538.0 MB` 进一步缩小至 `530.7 MB`。
