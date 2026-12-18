# AGENTS.md — `cangling-data` 工程规范

`cangling-data` 是苍灵空间数据底座的**多源遥感与空间数据 GPU 加速预处理与分布式 Worker 引擎**（当前内置高分系列 GF-1 / GF-2 / GF-6 / GF-7 等 L1A 级原始产品，并面向多格式遥感与空间数据持续扩展），负责将原始影像数据包转化为与参考底图精确配准、消除地形畸变与大气灰雾的标准化 COG 资产及精度溯源报告，无缝对接 `cangling-catalog` 入库流水线。

## 1. 核心数据红线（与 `cangling-catalog` 严格对齐）

1. **统一输出空间参考系**：默认输出 **CGCS2000（`EPSG:4490`）**（可选 `CGCS2000_GK3`/`CGCS2000_GK6`/`EPSG:4326`/`WGS84_UTM`/`EPSG:3857` 或任意 `EPSG:<code>`），输出 STAC 元数据与有效景边界（`footprint`）严格采用 WGS84 `[longitude, latitude]` 坐标顺序与 `MultiPolygon` 拓扑，自动处理反子午线与极区边界。
2. **时间标准**：所有解析自国产卫星 `.xml` 的采集时间（常见东八区北京时间或无时区本地时间，如 `CenterTime` / `StartTime`）必须显式按规范转换为 **UTC `TIMESTAMPTZ`（RFC 3339 `Z`）**。
3. **双层定量与视觉保真**：
   - `analytic_cog.tif` 保留 `UInt16`（`0` 为 `NoData`）全波段（`1:Blue, 2:Green, 3:Red, 4:NIR`）定量分析与 AI 训练精度；
   - `visual_cog.tif`（可选）与 `quicklook.webp` 输出经过暗目标去雾（DOS）、稳健分位数截断、Gamma 色调映射与近红外补偿全色融合后的自然真彩色 RGBA（透明无黑边）；
   - 同步输出 `accuracy_report.md` 与 `accuracy_report.json`，记录所用的高程模型（DEM）与基准参考影像（DOM）及几何精校正中误差。
4. **安全与无状态隔离**：
   - 解压 `.tar.gz` / `.tgz` / `.tar` / `.zip` 原始包时必须严格校验相对路径，拦截 `..` 路径穿越与符号链接逃逸（Zip-Slip 防护）。
   - 单景处理完全无状态（Halo 分块流式进出显存，峰值显存受 `--tile-size` 严格约束），支持单机单景 CLI、目录批处理 CLI 与多机多进程 Worker 并发抢占执行。
