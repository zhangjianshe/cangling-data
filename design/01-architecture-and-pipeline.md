# 01 — `cangling-data-gf` 高分原始影像 GPU 加速预处理与多机并行架构设计

## 1. 设计目标

解决国产高分系列（GF-1 / GF-2 / GF-6 / GF-7 等）L1A 原始产品包入库前的三大核心痛点：
1. **无投影与地形畸变**：原始 `.tiff` 无 CRS/GeoTransform，仅附带 `.rpb`（RPC00B 90 系数有理函数模型），需结合 DEM 执行逐像素三维正射校正（Orthorectification）。
2. **15～50 米无控系统偏移**：原生 RPC 轨道/姿态残差导致正射图与底图路网错位，需通过参考底图自动提取同名控制点（Tie Points）拟合像方仿射补偿参数实现 **亚像素～1-2 像素级位置校准**。
3. **10/12-bit 灰暗薄雾与全色多光谱分离**：原始 `UInt16` DN 值受瑞利散射影响偏蓝发灰、动态范围集中，且全色（0.8m/2m PAN）与多光谱（3.2m/8m MSS）分离，需融合高空间纹理与大气去雾色彩增强。
4. **高性能与多机横向扩展**：通过 **`wgpu`（Vulkan/Metal/DX12）Compute Shader** 将配准、RPC+DEM 双三次重采样、全色锐化融合算子在显存分块内一次性融合执行，无 GPU 节点自动回退 `rayon` 多核并行；同时提供 `run`（单景 CLI）与 `worker`（多机拉取任务守护进程）双模式。

---

## 2. 单景端到端流水线（5 阶段）

```mermaid
flowchart LR
    A["输入: 目录或 .tar.gz\n(*.xml + *.rpb + PAN/MSS.tiff)"] --> B["Stage 1: 安全解包与解析\nCRESDA XML + RPB 90系数\n牛顿迭代求精确地面包络"]
    B --> C["Stage 2: 自动位置精校准\n参考底图 Sobel 梯度提取\n网格归一化互相关/相位配准\nRANSAC 拟合6参数 RPC 补偿"]
    C --> D["Stage 3: Halo 分块算子融合\nwgpu WGSL / rayon CPU:\nDEM高程采样 + RPC反投 +\n4x4 Bicubic + 近红外补偿融合"]
    D --> E["Stage 4: 辐射去雾与增强\n全图16-bit直方图 + DOS去蓝雾\n1.5%-98.5%截断 + Gamma + USM"]
    E --> F["Stage 5: 标准资产写出\nanalytic_cog.tif (16-bit 4B)\nvisual_cog.tif (8-bit RGBA)\nquicklook.webp + stac_item.json"]
```

---

## 3. 核心算法规范

### 3.1 RPC00B 正反解与像方仿射精补偿
- 归一化地面坐标：
  $$P = \frac{\varphi - \varphi_0}{\varphi_s}, \quad L = \frac{\lambda - \lambda_0}{\lambda_s}, \quad H = \frac{h - h_0}{h_s}$$
- 20 项三次多项式基向量（严格遵循 NITF RPC00B 顺序）：
  $$[1, L, P, H, LP, LH, PH, L^2, P^2, H^2, PLH, L^3, LP^2, LH^2, L^2P, P^3, PH^2, L^2H, P^2H, H^3]$$
- 像方仿射补偿（吸收卫星姿态与轨道平移、旋转及尺度残差）：
  $$s = a_0 + a_1 s_{\text{rpc}} + a_2 l_{\text{rpc}}, \quad l = b_0 + b_1 s_{\text{rpc}} + b_2 l_{\text{rpc}}$$
- 反解 `(s, l, h) -> (lon, lat)` 采用 $2\times 2$ 解析雅可比牛顿-拉夫逊迭代，用于精确提取有效刈幅边界 `MultiPolygon`。

### 3.2 参考底图自动位置校准（Auto-Coregistration）
- 在重叠区布置均匀格网（默认 $6 \times 6$ 至 $8 \times 8$ 控制格网），将候选窗口与参考底图统一投影至局部等分辨率灰度块并计算 **Sobel 梯度幅值图**（对多时相季节植被变化、12-bit/8-bit 量纲差异与薄雾具有强不变性）。
- 在搜索半径（默认 $\pm 48\text{ px}$，足以覆盖 $\pm 50\text{ m}$ 原生 RPC 误差）内执行零均值归一化互相关（ZNCC）与二维抛物面亚像素峰值拟合，过滤低纹理区（水体/厚云）与低峰值旁瓣比（PSR）点。
- 通过 **RANSAC** 剔除误匹配外点，最小二乘求解 6 参数仿射补偿，直接注入后续 GPU 正射 Uniform，避免二次重采样模糊。

### 3.3 GPU 显存分块融合核（`src/shaders/preproc.wgsl`）
- 输出空间按 `tile_size × tile_size`（默认 `2048 × 2048`）分块调度：
  1. 根据分块四角与边中点经 RPC 投影求取源 `MSS`、`PAN` 与 `DEM` 的最小外接像素窗口（外扩 4 像素双三次卷积 Halo），按窗口从磁盘读取并上传 GPU Storage Buffer；
  2. 每个 GPU Workgroup（`16 × 16` 线程）并行计算每个输出像素的 DEM 双线性高程 → MSS RPC 坐标 + $4\times 4$ Catmull-Rom 双三次有效邻域插值 → PAN RPC 坐标 + $4\times 4$ 双三次插值；
  3. 若存在全色波段，在寄存器内直接完成**近红外补偿光谱保真全色融合**（基于整景采样回归权重 $P_{\text{syn}} = \sum_{k=1}^4 w_k \text{MSS}_k + w_0$ 调制空间高频细节增益 $\frac{P}{\max(P_{\text{syn}}, \epsilon)}$），写出 16-bit 4 波段分块。

### 3.4 暗目标去灰雾（Auto-DOS）与真彩色视觉增强
- 统计整景有效像素（非 `0`）各波段 `0..65535` 精确直方图；
- 提取 `0.5%` 分位暗目标基底作为瑞利散射程辐射估计 $\text{dark}_b$（保留 15% 自然暗调防止死黑），提取 `1.5%` 与 `98.8%` 分位作为拉伸上下限，结合 $\gamma = 1.25$、自然色彩饱和度微增强（`1.14x`）及轻量 `3×3` 反锐化掩模（USM），直出通透无黑边的 `visual_cog.tif` 与 `quicklook.webp`。

---

## 4. 与 `cangling-catalog` 的单机/多机协同协议

1. **进度流（`--json-progress`）**：每完成一个阶段或分块，向 `stdout` 输出单行 JSON：
   `{"event":"progress","stage":"ortho_fusion","pct":65,"message":"GPU 正射与全色融合中 (3/4 分块)"}`
2. **结果清单（`<output-dir>/preprocess_report.json` & `stac_item.json`）**：记录 `analytic_cog_path`、`visual_cog_path`、`quicklook_path`、`sha256`、`device_used`（如 `GPU: NVIDIA GeForce RTX 4060 Laptop GPU (Vulkan)`）、`coregistration`（内点数、校准前后像素/米级残差）、`radiometric`（各波段 DOS 暗基底与推荐拉伸区间）以及标准 STAC 1.0 元数据。
3. **多机 Worker 模式（`cangling-data-gf worker`）**：支持在多台 GPU/CPU 机器上并发启动多个进程，轮询编目中心预处理任务队列（拉取原始包 → 本地 GPU 预处理 → 上传产物并回报完成），实现水平线性扩容。
