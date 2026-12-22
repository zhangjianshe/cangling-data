#!/usr/bin/env python3
"""
export_google_base.py — 从 cis-map 自定义 .s (SFile / TileTools) 离线瓦片库导出 google-base 基准正射影像 (COG + VRT)

支持两种数据源访问模式：
  1. 本机直读模式（在 192.168.3.235 本机或已通过 NFS/SSHFS 挂载时）：
       python3 scripts/export_google_base.py --sfile-dir /mnt/cangling/sfile/google/2024 ...
  2. 远程 SSH 流式拉取模式（远端仅需 Python3 标准库 sqlite3，无需安装 GDAL / Pillow / NumPy）：
       python3 scripts/export_google_base.py --ssh root@192.168.3.235 --sfile-dir /mnt/cangling/sfile/google/2024 ...

核心特性：
  - 严格对齐 cis-map `cn.mapway.common.geo.tools.TileTools` 存储规范：
      * 目录名：chr('A' + max(z, 9))，分片库：{dir}_{x // 256}_{y // 256}.s
      * 表  名：{chr('A' + z)}_{x // 64}_{y // 64}，主键 ID = (x % 64) + 64 * (y % 64)
      * 网格系：Google / Leaflet WebMercator (EPSG:3857) XYZ，左上角 (-180°, +85.05112878°) 为原点
  - 自适应原级导出（--adaptive-zoom）：利用 SQLite 主键覆盖索引毫秒级探测格网内真实最高有效瓦片级别（例如重点区有 z=16 导 1.95m 并自动细分 0.5°×0.5° 象限，无 z=16 区自动按真实原级 z=15 3.9m / z=14 7.8m / z=13 15.6m 导出，绝不虚增放大浪费数百 GB 磁盘）
  - 多级父瓦片自动回退补洞（eff_z -> eff_z-1 -> ... -> min-fallback-zoom）：局部缺失瓦片自动裁剪放大父级瓦片无缝补齐
  - 零中间 TIFF 拷贝加速：内存拼接画布直写裸二进制 + 内存级 VRTRawRasterBand 单遍 `gdalwarp -of COG`
  - 多进程并发流式拉取（--workers N）、断点续导（--skip-existing）、磁盘余量安全阈值保护（--min-free-gb），以及每 N 幅自动原子刷新 `relativeToVRT="1"` 的 `google_base.vrt`。
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import math
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

try:
    import numpy as np
    from PIL import Image
except ImportError as exc:
    sys.stderr.write(
        f"[ERROR] 本机缺少 Python 图像拼接依赖 ({exc})，请在运行导出端安装 Pillow 与 numpy（远端 SSH 存储节点无需安装）。\n"
    )
    sys.exit(1)

ORIGIN_SHIFT = 20037508.342789244  # pi * 6378137.0 (EPSG:3857 half-circumference in meters)
MAX_MERCATOR_LAT = 85.0511287798066
STREAM_MAGIC = b"SFILE_STREAM_READY_V2\n"

# 远端 SSH 节点执行的纯标准库批量读取器（零第三方依赖，仅用 Python3 内置 sqlite3）
REMOTE_WORKER_CODE = r'''
import json, math, os, sqlite3, struct, sys
from collections import defaultdict

ROOT = sys.argv[1]
MAX_LAT = 85.0511287798066
sys.stdout.buffer.write(b"SFILE_STREAM_READY_V2\n")
sys.stdout.buffer.flush()

conn_cache = {}
table_cache = {}

def lonlat_to_xyz(lon_deg, lat_deg, zoom):
    lat_c = max(-MAX_LAT, min(MAX_LAT, lat_deg))
    n = 1 << zoom
    xf = (lon_deg + 180.0) / 360.0 * n
    yf = (1.0 - math.asinh(math.tan(math.radians(lat_c))) / math.pi) / 2.0 * n
    return max(0, min(n - 1, int(math.floor(xf)))), max(0, min(n - 1, int(math.floor(yf))))

def bbox_to_tile_range(bbox, zoom):
    min_lon, min_lat, max_lon, max_lat = bbox
    eps = 1e-9
    x0, y0 = lonlat_to_xyz(min_lon, max_lat, zoom)
    x1, y1 = lonlat_to_xyz(max(min_lon, max_lon - eps), max(min_lat, min_lat + eps), zoom)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return x0, y0, x1, y1

bad_db_warned = set()

def get_conn_and_tables(s_path):
    if s_path in conn_cache:
        return conn_cache[s_path], table_cache[s_path]
    if not os.path.isfile(s_path):
        return None, None
    if len(conn_cache) >= 48:
        for old_k, old_c in list(conn_cache.items()):
            if old_c is not None:
                try:
                    old_c.close()
                except Exception:
                    pass
                del conn_cache[old_k]
                table_cache.pop(old_k, None)
                break
    try:
        conn = sqlite3.connect(f"file:{s_path}?mode=ro", uri=True)
        tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        conn_cache[s_path] = conn
        table_cache[s_path] = tbls
        return conn, tbls
    except sqlite3.DatabaseError as exc:
        if s_path not in bad_db_warned:
            bad_db_warned.add(s_path)
            sys.stderr.write(f"[WARN] 跳过损坏的 .s 分片头文件 {s_path}: {exc}\n")
        conn_cache[s_path] = None
        table_cache[s_path] = set()
        return None, None

def count_hits_in_bbox(z, bbox):
    """Millisecond index-only probe counting how many valid tile IDs exist in `bbox` at `z`."""
    x0, y0, x1, y1 = bbox_to_tile_range(bbox, z)
    total = (x1 - x0 + 1) * (y1 - y0 + 1)
    if total <= 0:
        return 0, 0
    vz = z if z >= 9 else 9
    dch = chr(65 + vz)
    tch = chr(65 + z)
    tx0_blk, tx1_blk = x0 >> 6, x1 >> 6
    ty0_blk, ty1_blk = y0 >> 6, y1 >> 6

    hits = 0
    for bx in range(tx0_blk, tx1_blk + 1):
        for by in range(ty0_blk, ty1_blk + 1):
            s_path = f"{ROOT}/{dch}/{dch}_{bx >> 2}_{by >> 2}.s"
            conn, tbls = get_conn_and_tables(s_path)
            if conn is None:
                continue
            tbl = f"{tch}_{bx}_{by}"
            if tbl not in tbls:
                continue
            lx0 = max(x0, bx << 6) & 63
            lx1 = min(x1, (bx << 6) + 63) & 63
            ly0 = max(y0, by << 6) & 63
            ly1 = min(y1, (by << 6) + 63) & 63
            try:
                if lx0 == 0 and lx1 == 63 and ly0 == 0 and ly1 == 63:
                    row = conn.execute(f"SELECT COUNT(*) FROM [{tbl}]").fetchone()
                    hits += int(row[0]) if row else 0
                else:
                    min_id = (ly0 << 6) + lx0
                    max_id = (ly1 << 6) + lx1
                    for (tid,) in conn.execute(f"SELECT ID FROM [{tbl}] WHERE ID BETWEEN ? AND ?", (min_id, max_id)):
                        rx = tid & 63
                        ry = tid >> 6
                        if lx0 <= rx <= lx1 and ly0 <= ry <= ly1:
                            hits += 1
            except sqlite3.DatabaseError as exc:
                warn_key = f"{s_path}:{tbl}"
                if warn_key not in bad_db_warned:
                    bad_db_warned.add(warn_key)
                    sys.stderr.write(f"[WARN] 探测覆盖率时跳过损坏分片表 {warn_key}: {exc}\n")
    return hits, total

def fetch_tiles_at_zoom(z, coords):
    vz = z if z >= 9 else 9
    dch = chr(65 + vz)
    tch = chr(65 + z)
    by_db_tbl = defaultdict(list)
    for (x, y) in coords:
        s_path = f"{ROOT}/{dch}/{dch}_{x >> 8}_{y >> 8}.s"
        tbl = f"{tch}_{x >> 6}_{y >> 6}"
        tid = (x & 63) + ((y & 63) << 6)
        by_db_tbl[(s_path, tbl)].append((tid, x, y))

    found = {}
    for (s_path, tbl), items in by_db_tbl.items():
        conn, tbls = get_conn_and_tables(s_path)
        if conn is None or tbl not in tbls:
            continue
        id_map = {tid: (x, y) for (tid, x, y) in items}
        try:
            if len(id_map) >= 96:
                min_id = min(id_map)
                max_id = max(id_map)
                cur = conn.execute(f"SELECT ID, Data FROM [{tbl}] WHERE ID BETWEEN ? AND ?", (min_id, max_id))
            else:
                placeholders = ",".join("?" for _ in id_map)
                cur = conn.execute(f"SELECT ID, Data FROM [{tbl}] WHERE ID IN ({placeholders})", tuple(id_map.keys()))
            for tid, blob in cur:
                xy = id_map.get(tid)
                if xy is not None and blob:
                    found[xy] = bytes(blob)
        except sqlite3.DatabaseError as exc:
            warn_key = f"{s_path}:{tbl}"
            if warn_key not in bad_db_warned:
                bad_db_warned.add(warn_key)
                sys.stderr.write(f"[WARN] 分片表 {warn_key} 存在损坏页 ({exc})，降级为逐瓦片救援读取 + 父级补洞\n")
            for tid, xy in id_map.items():
                if xy in found:
                    continue
                try:
                    row = conn.execute(f"SELECT Data FROM [{tbl}] WHERE ID = ?", (tid,)).fetchone()
                    if row and row[0]:
                        found[xy] = bytes(row[0])
                except sqlite3.DatabaseError:
                    continue
    return found

out = sys.stdout.buffer
for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    req = json.loads(line)
    cmd = req.get("cmd", "fetch")
    if cmd == "quit":
        break
    if cmd == "probe":
        bbox = req["bbox"]
        max_z = int(req["max_z"])
        min_z = int(req["min_z"])
        counts = {}
        for cz in range(max_z, min_z - 1, -1):
            h, t = count_hits_in_bbox(cz, bbox)
            counts[str(cz)] = [h, t]
        payload = json.dumps(counts).encode("utf-8")
        out.write(struct.pack("<I", len(payload)))
        out.write(payload)
        out.flush()
        continue

    z = int(req["z"])
    min_z = int(req["min_z"])
    x0, x1 = int(req["x0"]), int(req["x1"])
    y0, y1 = int(req["y0"]), int(req["y1"])

    unresolved = {(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)}
    hits = fetch_tiles_at_zoom(z, unresolved)
    for (tx, ty), blob in hits.items():
        out.write(struct.pack("<BIII", z, tx, ty, len(blob)))
        out.write(blob)
        unresolved.discard((tx, ty))

    max_k = min(8, max(0, z - min_z))
    for k in range(1, max_k + 1):
        if not unresolved:
            break
        pz = z - k
        parent_to_children = defaultdict(list)
        for (tx, ty) in unresolved:
            parent_to_children[(tx >> k, ty >> k)].append((tx, ty))
        phits = fetch_tiles_at_zoom(pz, parent_to_children.keys())
        for (px, py), blob in phits.items():
            out.write(struct.pack("<BIII", pz, px, py, len(blob)))
            out.write(blob)
            for child in parent_to_children[(px, py)]:
                unresolved.discard(child)

    out.write(struct.pack("<BIII", 255, 0, 0, 0))
    out.flush()
'''


def lonlat_to_xyz(lon_deg: float, lat_deg: float, zoom: int) -> Tuple[int, int]:
    lat_clamped = max(-MAX_MERCATOR_LAT, min(MAX_MERCATOR_LAT, lat_deg))
    n = 1 << zoom
    xf = (lon_deg + 180.0) / 360.0 * n
    lat_rad = math.radians(lat_clamped)
    yf = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    x = max(0, min(n - 1, int(math.floor(xf))))
    y = max(0, min(n - 1, int(math.floor(yf))))
    return x, y


def bbox_to_tile_range(bbox: Tuple[float, float, float, float], zoom: int) -> Tuple[int, int, int, int]:
    min_lon, min_lat, max_lon, max_lat = bbox
    eps = 1e-9
    x0, y0 = lonlat_to_xyz(min_lon, max_lat, zoom)
    x1, y1 = lonlat_to_xyz(max(min_lon, max_lon - eps), max(min_lat, min_lat + eps), zoom)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return x0, y0, x1, y1


def tile_range_mercator_ullr(x0: int, y0: int, x1: int, y1: int, zoom: int) -> Tuple[float, float, float, float]:
    n = float(1 << zoom)
    tile_span_m = (2.0 * ORIGIN_SHIFT) / n
    west_m = -ORIGIN_SHIFT + x0 * tile_span_m
    north_m = ORIGIN_SHIFT - y0 * tile_span_m
    east_m = -ORIGIN_SHIFT + (x1 + 1) * tile_span_m
    south_m = ORIGIN_SHIFT - (y1 + 1) * tile_span_m
    return west_m, north_m, east_m, south_m


class LocalSFileSource:
    """In-process reader for local / NFS-mounted cis-map .s tile databases."""

    def __init__(self, root_dir: str) -> None:
        self.root = root_dir
        self._conns: Dict[str, Optional[sqlite3.Connection]] = {}
        self._tables: Dict[str, Set[str]] = {}
        self._warned_corrupt: Set[str] = set()

    def close(self) -> None:
        for conn in self._conns.values():
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        self._conns.clear()
        self._tables.clear()

    def _get_conn(self, s_path: str) -> Tuple[Optional[sqlite3.Connection], Optional[Set[str]]]:
        if s_path in self._conns:
            return self._conns[s_path], self._tables[s_path]
        if not os.path.isfile(s_path):
            return None, None
        if len(self._conns) >= 48:
            for old_k, old_c in list(self._conns.items()):
                if old_c is not None:
                    try:
                        old_c.close()
                    except Exception:
                        pass
                    del self._conns[old_k]
                    self._tables.pop(old_k, None)
                    break
        try:
            conn = sqlite3.connect(f"file:{s_path}?mode=ro", uri=True)
            tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            self._conns[s_path] = conn
            self._tables[s_path] = tbls
            return conn, tbls
        except sqlite3.DatabaseError as exc:
            if s_path not in self._warned_corrupt:
                self._warned_corrupt.add(s_path)
                print(f"[WARN] 跳过损坏的 .s 分片头文件 {s_path}: {exc}", flush=True)
            self._conns[s_path] = None
            self._tables[s_path] = set()
            return None, None

    def probe_zoom_coverage(
        self, bbox: Tuple[float, float, float, float], max_z: int, min_z: int
    ) -> Dict[int, Tuple[int, int]]:
        res: Dict[int, Tuple[int, int]] = {}
        for z in range(max_z, min_z - 1, -1):
            x0, y0, x1, y1 = bbox_to_tile_range(bbox, z)
            total = (x1 - x0 + 1) * (y1 - y0 + 1)
            vz = max(z, 9)
            dch = chr(65 + vz)
            tch = chr(65 + z)
            hits = 0
            for bx in range(x0 >> 6, (x1 >> 6) + 1):
                for by in range(y0 >> 6, (y1 >> 6) + 1):
                    s_path = f"{self.root}/{dch}/{dch}_{bx >> 2}_{by >> 2}.s"
                    conn, tbls = self._get_conn(s_path)
                    if conn is None or tbls is None:
                        continue
                    tbl = f"{tch}_{bx}_{by}"
                    if tbl not in tbls:
                        continue
                    lx0 = max(x0, bx << 6) & 63
                    lx1 = min(x1, (bx << 6) + 63) & 63
                    ly0 = max(y0, by << 6) & 63
                    ly1 = min(y1, (by << 6) + 63) & 63
                    try:
                        if lx0 == 0 and lx1 == 63 and ly0 == 0 and ly1 == 63:
                            row = conn.execute(f"SELECT COUNT(*) FROM [{tbl}]").fetchone()
                            hits += int(row[0]) if row else 0
                        else:
                            min_id = (ly0 << 6) + lx0
                            max_id = (ly1 << 6) + lx1
                            for (tid,) in conn.execute(
                                f"SELECT ID FROM [{tbl}] WHERE ID BETWEEN ? AND ?", (min_id, max_id)
                            ):
                                rx = tid & 63
                                ry = tid >> 6
                                if lx0 <= rx <= lx1 and ly0 <= ry <= ly1:
                                    hits += 1
                    except sqlite3.DatabaseError as exc:
                        warn_key = f"{s_path}:{tbl}"
                        if warn_key not in self._warned_corrupt:
                            self._warned_corrupt.add(warn_key)
                            print(f"[WARN] 探测覆盖率时跳过损坏分片表 {warn_key}: {exc}", flush=True)
            res[z] = (hits, total)
        return res

    def _fetch_at_zoom(self, z: int, coords: Iterable[Tuple[int, int]]) -> Dict[Tuple[int, int], bytes]:
        vz = max(z, 9)
        dch = chr(65 + vz)
        tch = chr(65 + z)
        by_db_tbl: Dict[Tuple[str, str], List[Tuple[int, int, int]]] = defaultdict(list)
        for (x, y) in coords:
            s_path = f"{self.root}/{dch}/{dch}_{x >> 8}_{y >> 8}.s"
            tbl = f"{tch}_{x >> 6}_{y >> 6}"
            tid = (x & 63) + ((y & 63) << 6)
            by_db_tbl[(s_path, tbl)].append((tid, x, y))

        found: Dict[Tuple[int, int], bytes] = {}
        for (s_path, tbl), items in by_db_tbl.items():
            conn, tbls = self._get_conn(s_path)
            if conn is None or tbls is None or tbl not in tbls:
                continue
            id_map = {tid: (x, y) for (tid, x, y) in items}
            try:
                if len(id_map) >= 96:
                    cur = conn.execute(
                        f"SELECT ID, Data FROM [{tbl}] WHERE ID BETWEEN ? AND ?",
                        (min(id_map), max(id_map)),
                    )
                else:
                    placeholders = ",".join("?" for _ in id_map)
                    cur = conn.execute(
                        f"SELECT ID, Data FROM [{tbl}] WHERE ID IN ({placeholders})",
                        tuple(id_map.keys()),
                    )
                for tid, blob in cur:
                    xy = id_map.get(tid)
                    if xy is not None and blob:
                        found[xy] = bytes(blob)
            except sqlite3.DatabaseError as exc:
                warn_key = f"{s_path}:{tbl}"
                if warn_key not in self._warned_corrupt:
                    self._warned_corrupt.add(warn_key)
                    print(
                        f"[WARN] 分片表 {warn_key} 存在损坏页 ({exc})，自动切换逐瓦片救援读取 + 父级补洞",
                        flush=True,
                    )
                for tid, xy in id_map.items():
                    if xy in found:
                        continue
                    try:
                        row = conn.execute(
                            f"SELECT Data FROM [{tbl}] WHERE ID = ?", (tid,)
                        ).fetchone()
                        if row and row[0]:
                            found[xy] = bytes(row[0])
                    except sqlite3.DatabaseError:
                        continue
        return found

    def stream_tile_window(
        self, z: int, min_z: int, x0: int, y0: int, x1: int, y1: int
    ) -> Iterator[Tuple[int, int, int, bytes]]:
        unresolved: Set[Tuple[int, int]] = {
            (x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)
        }
        hits = self._fetch_at_zoom(z, unresolved)
        for (tx, ty), blob in hits.items():
            unresolved.discard((tx, ty))
            yield (z, tx, ty, blob)

        max_k = min(8, max(0, z - min_z))
        for k in range(1, max_k + 1):
            if not unresolved:
                break
            pz = z - k
            parent_to_children: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
            for (tx, ty) in unresolved:
                parent_to_children[(tx >> k, ty >> k)].append((tx, ty))
            phits = self._fetch_at_zoom(pz, parent_to_children.keys())
            for (px, py), blob in phits.items():
                for child in parent_to_children[(px, py)]:
                    unresolved.discard(child)
                yield (pz, px, py, blob)


class RemoteSshSFileSource:
    """Persistent SSH binary streaming client for remote cis-map .s tile databases."""

    def __init__(self, ssh_target: str, remote_sfile_dir: str, ssh_port: Optional[int] = None) -> None:
        self._ssh_target = ssh_target
        self._remote_dir = remote_sfile_dir
        self._ssh_port = ssh_port
        self._proc: Optional[subprocess.Popen] = None
        self._connect()

    def _connect(self) -> None:
        self.close()
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=20",
            "-o",
            "ServerAliveInterval=20",
            "-o",
            "ServerAliveCountMax=3",
        ]
        if self._ssh_port:
            cmd.extend(["-p", str(self._ssh_port)])
        b64_code = base64.b64encode(REMOTE_WORKER_CODE.encode("utf-8")).decode("ascii")
        remote_cmd = (
            f"python3 -u -c \"import base64;exec(base64.b64decode('{b64_code}').decode('utf-8'))\" "
            + subprocess.list2cmdline([self._remote_dir])
        )
        cmd.extend([self._ssh_target, remote_cmd])

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None
        banner_lines = 0
        while True:
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
                raise RuntimeError(f"远程 SSH SFile 读取器启动失败 ({self._ssh_target}:{self._remote_dir}): {err}")
            if line == STREAM_MAGIC:
                break
            banner_lines += 1
            if banner_lines > 50:
                raise RuntimeError(f"远程 SSH 输出未找到握手标识: {line!r}")
        self._proc = proc

    def ensure_alive(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._connect()

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.write(b'{"cmd":"quit"}\n')
                        self._proc.stdin.flush()
                        self._proc.stdin.close()
                    self._proc.wait(timeout=2)
                except Exception:
                    self._proc.kill()
            self._proc = None

    def _read_exact(self, n: int) -> bytes:
        assert self._proc is not None and self._proc.stdout is not None
        chunks = []
        rem = n
        while rem > 0:
            buf = self._proc.stdout.read(rem)
            if not buf:
                err = self._proc.stderr.read().decode("utf-8", "replace") if self._proc.stderr else ""
                raise RuntimeError(f"SSH 数据流意外中断 (剩余 {rem} bytes): {err}")
            chunks.append(buf)
            rem -= len(buf)
        return b"".join(chunks) if len(chunks) > 1 else chunks[0]

    def probe_zoom_coverage(
        self, bbox: Tuple[float, float, float, float], max_z: int, min_z: int
    ) -> Dict[int, Tuple[int, int]]:
        self.ensure_alive()
        assert self._proc is not None and self._proc.stdin is not None
        req = json.dumps({"cmd": "probe", "bbox": list(bbox), "max_z": max_z, "min_z": min_z}) + "\n"
        self._proc.stdin.write(req.encode("utf-8"))
        self._proc.stdin.flush()
        plen = struct.unpack("<I", self._read_exact(4))[0]
        doc = json.loads(self._read_exact(plen).decode("utf-8"))
        return {int(k): (int(v[0]), int(v[1])) for k, v in doc.items()}

    def stream_tile_window(
        self, z: int, min_z: int, x0: int, y0: int, x1: int, y1: int
    ) -> Iterator[Tuple[int, int, int, bytes]]:
        self.ensure_alive()
        assert self._proc is not None and self._proc.stdin is not None
        req = json.dumps({"cmd": "fetch", "z": z, "min_z": min_z, "x0": x0, "y0": y0, "x1": x1, "y1": y1}) + "\n"
        self._proc.stdin.write(req.encode("utf-8"))
        self._proc.stdin.flush()

        while True:
            hdr = self._read_exact(13)
            rz, rx, ry, dlen = struct.unpack("<BIII", hdr)
            if rz == 255:
                break
            payload = self._read_exact(dlen) if dlen > 0 else b""
            yield (rz, rx, ry, payload)


def choose_adaptive_zoom(
    cov_by_zoom: Dict[int, Tuple[int, int]],
    max_z: int,
    min_z: int,
    min_coverage_ratio: float = 0.05,
) -> Optional[int]:
    """
    Pick the highest zoom `z in [min_z..max_z]` that has meaningful native tile coverage
    (>= `min_coverage_ratio` of cell tiles, or >= 64 tiles), falling back to the lowest zoom with any tile.
    """
    best_any: Optional[int] = None
    for z in range(max_z, min_z - 1, -1):
        hits, total = cov_by_zoom.get(z, (0, 0))
        if hits <= 0 or total <= 0:
            continue
        if best_any is None:
            best_any = z
        ratio = hits / float(total)
        if ratio >= min_coverage_ratio or hits >= 128 or z == min_z:
            return z
    return best_any


def decode_rgb_tile(blob: bytes) -> Optional[Image.Image]:
    try:
        img = Image.open(io.BytesIO(blob))
        img.load()
        if img.mode != "RGB":
            img = img.convert("RGB")
        if img.size != (256, 256):
            img = img.resize((256, 256), Image.Resampling.BILINEAR)
        return img
    except Exception:
        return None


def probe_scene_bbox(scene_path: Path, cangling_data_bin: Optional[Path]) -> Tuple[float, float, float, float]:
    if cangling_data_bin and cangling_data_bin.is_file():
        res = subprocess.run(
            [str(cangling_data_bin), "probe", "--input", str(scene_path)],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            doc = json.loads(res.stdout)
            bbox = doc.get("estimated_bbox_wgs84") or doc.get("bbox_wgs84") or doc.get("bbox")
            if bbox and len(bbox) == 4:
                return (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))

    m = re.search(r"([EW])(\d+(?:\.\d+)?)_([NS])(\d+(?:\.\d+)?)", scene_path.name, re.I)
    if m:
        lon = float(m.group(2)) * (-1.0 if m.group(1).upper() == "W" else 1.0)
        lat = float(m.group(4)) * (-1.0 if m.group(3).upper() == "S" else 1.0)
        return (lon - 0.25, lat - 0.25, lon + 0.25, lat + 0.25)

    raise RuntimeError(f"无法从 {scene_path} 自动探测景范围，请显式指定 --bbox min_lon,min_lat,max_lon,max_lat")


def load_china_land_cells(selected_tiles_txt: Path) -> List[Tuple[str, Tuple[float, float, float, float]]]:
    """Parse Copernicus `selected_tiles.txt` (1,131 1°x1° cells covering China land & coast) and sort core eastern/central regions first."""
    cells: List[Tuple[str, Tuple[float, float, float, float]]] = []
    pat = re.compile(r"_([NS])(\d{2})_00_([EW])(\d{3})_00_")
    for line in selected_tiles_txt.read_text(encoding="utf-8").splitlines():
        m = pat.search(line.strip())
        if not m:
            continue
        lat = int(m.group(2)) * (-1 if m.group(1) == "S" else 1)
        lon = int(m.group(4)) * (-1 if m.group(3) == "W" else 1)
        cell_id = f"{m.group(1)}{int(m.group(2)):02d}_{m.group(3)}{int(m.group(4)):03d}"
        cells.append((cell_id, (float(lon), float(lat), float(lon + 1), float(lat + 1))))

    # Priority order: active Shandong/Central/Eastern China regions first (closest to 116E, 35N), then outwards
    cells.sort(key=lambda item: ((item[1][0] + 0.5 - 116.0) ** 2 + (item[1][1] + 0.5 - 35.0) ** 2))
    return cells


def split_bbox_into_cells(
    bbox: Tuple[float, float, float, float], grid_deg: float
) -> List[Tuple[str, Tuple[float, float, float, float]]]:
    min_lon, min_lat, max_lon, max_lat = bbox
    span_lon = max_lon - min_lon
    span_lat = max_lat - min_lat
    if grid_deg <= 0 or (span_lon <= grid_deg * 1.15 and span_lat <= grid_deg * 1.15):
        ns = "N" if min_lat >= 0 else "S"
        ew = "E" if min_lon >= 0 else "W"
        tag = f"{ns}{abs(min_lat):.2f}_{ew}{abs(min_lon):.2f}".replace(".", "p")
        return [(tag, bbox)]

    cells: List[Tuple[str, Tuple[float, float, float, float]]] = []
    y = min_lat
    while y < max_lat - 1e-9:
        y_next = min(max_lat, round(y + grid_deg, 8))
        x = min_lon
        while x < max_lon - 1e-9:
            x_next = min(max_lon, round(x + grid_deg, 8))
            ns = "N" if y >= 0 else "S"
            ew = "E" if x >= 0 else "W"
            if abs(grid_deg - round(grid_deg)) < 1e-6 and abs(x - round(x)) < 1e-6 and abs(y - round(y)) < 1e-6:
                tag = f"{ns}{abs(int(round(y))):02d}_{ew}{abs(int(round(x))):03d}"
            else:
                tag = f"{ns}{abs(y):.2f}_{ew}{abs(x):.2f}".replace(".", "p")
            cells.append((tag, (x, y, x_next, y_next)))
            x = x_next
        y = y_next
    return cells


def write_raw_mercator_vrt(
    vrt_file: Path,
    raw_filename: str,
    width: int,
    height: int,
    west_m: float,
    north_m: float,
    east_m: float,
    south_m: float,
) -> None:
    px_x = (east_m - west_m) / float(width)
    px_y = (south_m - north_m) / float(height)  # negative
    line_off = width * 3
    vrt_xml = f"""<VRTDataset rasterXSize="{width}" rasterYSize="{height}">
  <SRS>EPSG:3857</SRS>
  <GeoTransform>{west_m:.10f}, {px_x:.12f}, 0.0, {north_m:.10f}, 0.0, {px_y:.12f}</GeoTransform>
  <VRTRasterBand dataType="Byte" band="1" subClass="VRTRawRasterBand">
    <ColorInterp>Red</ColorInterp>
    <SourceFilename relativeToVRT="1">{raw_filename}</SourceFilename>
    <ImageOffset>0</ImageOffset>
    <PixelOffset>3</PixelOffset>
    <LineOffset>{line_off}</LineOffset>
  </VRTRasterBand>
  <VRTRasterBand dataType="Byte" band="2" subClass="VRTRawRasterBand">
    <ColorInterp>Green</ColorInterp>
    <SourceFilename relativeToVRT="1">{raw_filename}</SourceFilename>
    <ImageOffset>1</ImageOffset>
    <PixelOffset>3</PixelOffset>
    <LineOffset>{line_off}</LineOffset>
  </VRTRasterBand>
  <VRTRasterBand dataType="Byte" band="3" subClass="VRTRawRasterBand">
    <ColorInterp>Blue</ColorInterp>
    <SourceFilename relativeToVRT="1">{raw_filename}</SourceFilename>
    <ImageOffset>2</ImageOffset>
    <PixelOffset>3</PixelOffset>
    <LineOffset>{line_off}</LineOffset>
  </VRTRasterBand>
</VRTDataset>
"""
    vrt_file.write_text(vrt_xml, encoding="utf-8")


def export_single_cell_cog(
    source,
    cell_bbox: Tuple[float, float, float, float],
    zoom: int,
    min_fallback_zoom: int,
    out_cog_path: Path,
    staging_root: Path,
    target_crs: str,
    compress: str,
    jpeg_quality: int,
    gdal_threads: int = 4,
) -> Tuple[int, int, int]:
    """
    Fetch tiles for `cell_bbox`, assemble EPSG:3857 RGB raw buffer, and warp directly via VRTRawRasterBand to COG.
    Returns `(native_hits, fallback_filled, total_tiles)`.
    """
    x0, y0, x1, y1 = bbox_to_tile_range(cell_bbox, zoom)
    cols = x1 - x0 + 1
    rows = y1 - y0 + 1
    total_tiles = cols * rows

    canvas = np.zeros((rows * 256, cols * 256, 3), dtype=np.uint8)
    filled_mask = np.zeros((rows, cols), dtype=bool)
    native_hits = 0
    parent_packets: List[Tuple[int, int, int, bytes]] = []

    corrupt_native_coords: List[Tuple[int, int]] = []
    for rz, rx, ry, blob in source.stream_tile_window(zoom, min_fallback_zoom, x0, y0, x1, y1):
        if rz == zoom:
            img = decode_rgb_tile(blob)
            if img is None:
                corrupt_native_coords.append((rx, ry))
                continue
            arr = np.asarray(img, dtype=np.uint8)
            c = rx - x0
            r = ry - y0
            if 0 <= r < rows and 0 <= c < cols:
                canvas[r * 256 : (r + 1) * 256, c * 256 : (c + 1) * 256, :] = arr
                filled_mask[r, c] = True
                native_hits += 1
        else:
            parent_packets.append((rz, rx, ry, blob))

    # If any native-zoom JPEG/PNG blob was truncated on disk, fetch parent zoom tiles to fill its hole
    if corrupt_native_coords and hasattr(source, "_fetch_at_zoom"):
        rem = set(corrupt_native_coords)
        for k in range(1, min(8, max(0, zoom - min_fallback_zoom)) + 1):
            if not rem:
                break
            pz = zoom - k
            p_to_c: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
            for (tx, ty) in rem:
                p_to_c[(tx >> k, ty >> k)].append((tx, ty))
            for (px, py), pblob in source._fetch_at_zoom(pz, p_to_c.keys()).items():
                if decode_rgb_tile(pblob) is not None:
                    parent_packets.append((pz, px, py, pblob))
                    for ch in p_to_c[(px, py)]:
                        rem.discard(ch)

    fallback_filled = 0
    if native_hits < total_tiles and parent_packets:
        parent_packets.sort(key=lambda item: item[0], reverse=True)
        for pz, px, py, blob in parent_packets:
            k = zoom - pz
            if k <= 0 or k > 8:
                continue
            span = 1 << k
            cx_start = max(x0, px << k)
            cx_end = min(x1, ((px + 1) << k) - 1)
            cy_start = max(y0, py << k)
            cy_end = min(y1, ((py + 1) << k) - 1)

            need_any = False
            for ty in range(cy_start, cy_end + 1):
                for tx in range(cx_start, cx_end + 1):
                    if not filled_mask[ty - y0, tx - x0]:
                        need_any = True
                        break
                if need_any:
                    break
            if not need_any:
                continue

            p_img = decode_rgb_tile(blob)
            if p_img is None:
                continue

            for ty in range(cy_start, cy_end + 1):
                r = ty - y0
                sub_y = ty & (span - 1)
                py0 = (sub_y * 256) // span
                py1 = max(py0 + 1, ((sub_y + 1) * 256) // span)
                for tx in range(cx_start, cx_end + 1):
                    c = tx - x0
                    if filled_mask[r, c]:
                        continue
                    sub_x = tx & (span - 1)
                    px0 = (sub_x * 256) // span
                    px1 = max(px0 + 1, ((sub_x + 1) * 256) // span)
                    patch = p_img.crop((px0, py0, px1, py1)).resize((256, 256), Image.Resampling.BILINEAR)
                    canvas[r * 256 : (r + 1) * 256, c * 256 : (c + 1) * 256, :] = np.asarray(patch, dtype=np.uint8)
                    filled_mask[r, c] = True
                    fallback_filled += 1

    if native_hits + fallback_filled == 0:
        return (0, 0, total_tiles)

    has_missing = (native_hits + fallback_filled) < total_tiles
    if has_missing:
        valid_tile_mask = np.repeat(np.repeat(filled_mask, 256, axis=0), 256, axis=1)
        pure_black_valid = valid_tile_mask & (canvas[:, :, 0] == 0) & (canvas[:, :, 1] == 0) & (canvas[:, :, 2] == 0)
        canvas[pure_black_valid] = 1

    west_m, north_m, east_m, south_m = tile_range_mercator_ullr(x0, y0, x1, y1, zoom)
    out_cog_path.parent.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="gb_cell_", dir=str(staging_root)) as tmp_dir:
        tmp_p = Path(tmp_dir)
        raw_bin = tmp_p / "mercator.raw"
        raw_vrt = tmp_p / "mercator_3857.vrt"
        canvas.tofile(raw_bin)
        w_px = cols * 256
        h_px = rows * 256
        del canvas
        write_raw_mercator_vrt(raw_vrt, raw_bin.name, w_px, h_px, west_m, north_m, east_m, south_m)

        eff_compress = compress.upper()
        if has_missing and eff_compress == "JPEG":
            eff_compress = "WEBP"

        tmp_out_cog = tmp_p / (out_cog_path.name + ".part.tif")

        nthr = str(max(1, gdal_threads))
        cog_opts = [
            "-of",
            "COG",
            "-co",
            f"COMPRESS={eff_compress}",
            "-co",
            "BLOCKSIZE=512",
            "-co",
            f"NUM_THREADS={nthr}",
            "-co",
            "OVERVIEWS=AUTO",
            "-co",
            "BIGTIFF=IF_SAFER",
        ]
        if eff_compress in ("JPEG", "WEBP"):
            cog_opts.extend(["-co", f"QUALITY={jpeg_quality}"])

        norm_crs = target_crs.strip().upper()
        if norm_crs == "EPSG:3857":
            cmd = ["gdal_translate", "-q"]
            if has_missing:
                cmd.extend(["-a_nodata", "0"])
            cmd.extend(cog_opts + [str(raw_vrt), str(tmp_out_cog)])
            subprocess.run(cmd, check=True)
        else:
            min_lon, min_lat, max_lon, max_lat = cell_bbox
            cmd = [
                "gdalwarp",
                "-q",
                "-overwrite",
                "-s_srs",
                "EPSG:3857",
                "-t_srs",
                norm_crs,
                "-te",
                f"{min_lon:.8f}",
                f"{min_lat:.8f}",
                f"{max_lon:.8f}",
                f"{max_lat:.8f}",
                "-r",
                "bilinear",
                "-multi",
                "-wm",
                "512",
                "-wo",
                f"NUM_THREADS={nthr}",
            ]
            if has_missing:
                cmd.extend(["-srcnodata", "0 0 0", "-dstnodata", "0 0 0"])
            cmd.extend(cog_opts + [str(raw_vrt), str(tmp_out_cog)])
            subprocess.run(cmd, check=True)

        shutil.move(str(tmp_out_cog), str(out_cog_path))

    return (native_hits, fallback_filled, total_tiles)


def build_portable_vrt_atomic(vrt_path: Path, cog_files: List[Path]) -> None:
    """Atomically build a portable `relativeToVRT="1"` VRT mosaic so live readers never see a partial VRT."""
    if not cog_files:
        return
    vrt_dir = vrt_path.parent.resolve()
    vrt_dir.mkdir(parents=True, exist_ok=True)
    rel_list = [os.path.relpath(p.resolve(), vrt_dir) for p in sorted(cog_files)]
    tmp_vrt = vrt_dir / f".{vrt_path.name}.tmp.vrt"

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
        for rel in rel_list:
            tf.write(rel + "\n")
        list_file = tf.name

    try:
        subprocess.run(
            [
                "gdalbuildvrt",
                "-q",
                "-resolution",
                "highest",
                "-overwrite",
                "-input_file_list",
                list_file,
                tmp_vrt.name,
            ],
            cwd=str(vrt_dir),
            check=True,
        )
        tmp_vrt.replace(vrt_path)
    finally:
        if os.path.exists(list_file):
            os.unlink(list_file)
        if tmp_vrt.exists():
            tmp_vrt.unlink(missing_ok=True)


def parse_bbox_arg(raw: str) -> Tuple[float, float, float, float]:
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--bbox 格式必须为 min_lon,min_lat,max_lon,max_lat")
    w, s, e, n = parts
    if w >= e or s >= n:
        raise argparse.ArgumentTypeError(f"--bbox 范围无效: {parts} (需满足 min_lon < max_lon 且 min_lat < max_lat)")
    return (w, s, e, n)


def find_existing_cell_outputs(tiles_dir: Path, name_prefix: str, cell_tag: str) -> List[Path]:
    """Return existing completed COGs matching `cell_tag` (either full 1x1 cell or 0.5x0.5 quadrants `_q0.._q3`)."""
    direct = list(tiles_dir.glob(f"{name_prefix}_z*_{cell_tag}.tif"))
    if direct and all(p.stat().st_size > 1024 for p in direct):
        return direct
    quads = list(tiles_dir.glob(f"{name_prefix}_z*_{cell_tag}_q*.tif"))
    if len(quads) == 4 and all(p.stat().st_size > 1024 for p in quads):
        return quads
    return []


def main() -> int:
    default_base = os.environ.get("CANGLING_BASE_DATA_DIR", "/zjs/satway/cangling-base-data")
    default_out_dir = os.path.join(default_base, "ref")
    default_sfile = "/mnt/cangling/sfile/google/2024"

    parser = argparse.ArgumentParser(
        description="从 cis-map 自定义 .s (SFile) Google 离线瓦片库导出 google-base 基准正射影像 (COG + VRT)"
    )
    parser.add_argument("--sfile-dir", default=default_sfile, help=f".s 瓦片数据库根目录（默认: {default_sfile}）")
    parser.add_argument("--ssh", default=None, help="可选远程 SSH 主机（如 root@192.168.3.235）")
    parser.add_argument("--ssh-port", type=int, default=None, help="可选远程 SSH 端口")

    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--bbox", type=parse_bbox_arg, help="导出经纬度范围: min_lon,min_lat,max_lon,max_lat")
    scope.add_argument("--from-scene", type=Path, help="根据高分原始包 (.tar.gz / 目录 / .tif) 自动外扩导出")
    scope.add_argument(
        "--preset",
        choices=["china-land", "china-bbox"],
        help="全国范围批量分幅导出: china-land（1,131 幅中国陆域 1°×1° 格网）或 china-bbox（73,18,135.5,53.6）",
    )

    parser.add_argument("--scene-pad-deg", type=float, default=0.06, help="--from-scene 外扩度数（默认 0.06°）")
    parser.add_argument("--zoom", "-z", type=int, default=16, help="最高目标瓦片级别（默认 16 ≈ 1.95m）")
    parser.add_argument("--min-fallback-zoom", type=int, default=12, help="最低回退补洞级别（默认 12）")
    parser.add_argument(
        "--adaptive-zoom",
        action="store_true",
        help="自适应每个格网的真实最高可用级别（不虚增放大低级别区域，节省数百 GB 磁盘；--preset 模式下推荐开启）",
    )
    parser.add_argument("--grid-deg", type=float, default=0.5, help="分幅格网度数（默认 0.5°；0 为不分幅）")
    parser.add_argument("--tiles-list", type=Path, default=None, help="自定义 china-land 1°×1° 格网清单 selected_tiles.txt 路径")
    parser.add_argument("--staging-dir", type=Path, default=None, help="临时拼接缓存目录（推荐指向 /dev/shm 内存盘加速）")
    parser.add_argument("--output-dir", "-o", type=Path, default=Path(default_out_dir), help="基准影像输出目录")
    parser.add_argument("--name", default="google_base", help="输出基准数据集名称前缀（默认 google_base）")
    parser.add_argument("--target-crs", default="EPSG:4326", help="输出空间参考系（默认 EPSG:4326）")
    parser.add_argument("--compress", choices=["jpeg", "webp", "zstd", "deflate"], default="jpeg", help="COG 压缩算法")
    parser.add_argument("--quality", type=int, default=85, help="JPEG/WEBP 压缩质量 (1..100，默认 85)")
    parser.add_argument("--workers", "-j", type=int, default=4, help="并发导出工作线程数（默认 4）")
    parser.add_argument("--min-free-gb", type=float, default=55.0, help="目标磁盘最小保留剩余空间 GiB（默认 55 GiB）")
    parser.add_argument("--vrt-refresh-every", type=int, default=20, help="每完成 N 个格网自动刷新一次 VRT（默认 20）")
    parser.add_argument("--skip-existing", action="store_true", help="跳过已完成分幅（支持断点续导）")
    parser.add_argument("--max-cells", type=int, default=None, help="最多处理前 N 个格网（测试用）")

    args = parser.parse_args()

    for tool in ("gdal_translate", "gdalwarp", "gdalbuildvrt"):
        if shutil.which(tool) is None:
            sys.stderr.write(f"[ERROR] 未找到 GDAL 命令行工具 `{tool}`。\n")
            return 1

    if not (2 <= args.zoom <= 21):
        sys.stderr.write("[ERROR] --zoom 必须在 2..21 之间。\n")
        return 1
    min_fb = min(args.zoom, max(2, args.min_fallback_zoom))

    if args.ssh is None and not os.path.isdir(args.sfile_dir):
        sys.stderr.write(
            f"[ERROR] 本机未找到目录 {args.sfile_dir}；若从远程节点拉取请添加 `--ssh root@192.168.3.235`。\n"
        )
        return 1

    cangling_bin = Path(__file__).resolve().parent.parent / "target" / "release" / "cangling-data"
    if args.preset == "china-land":
        sel_candidates = []
        if args.tiles_list is not None:
            sel_candidates.append(args.tiles_list)
        sel_candidates.extend([
            Path(default_base) / "dem" / "china-cop30" / "selected_tiles.txt",
            Path("/zjs/satway/cangling-base-data/dem/china-cop30/selected_tiles.txt"),
            Path("/zjs/satway/datasets/cangling-map/dem/china-cop30/selected_tiles.txt"),
        ])
        sel_file = next((p for p in sel_candidates if p.is_file()), None)
        if sel_file is not None:
            cells = load_china_land_cells(sel_file)
            print(f"[INFO] 已加载中国陆域 1°×1° 格网清单 {sel_file}（共 {len(cells)} 幅，按中东部核心区向外围排序）", flush=True)
        else:
            cells = split_bbox_into_cells((73.0, 18.0, 135.5, 53.6), 1.0)
    elif args.preset == "china-bbox":
        gdeg = args.grid_deg if args.grid_deg > 0 else 1.0
        cells = split_bbox_into_cells((73.0, 18.0, 135.5, 53.6), gdeg)
    elif args.from_scene is not None:
        sbbox = probe_scene_bbox(args.from_scene, cangling_bin)
        pad = max(0.0, args.scene_pad_deg)
        padded = (sbbox[0] - pad, sbbox[1] - pad, sbbox[2] + pad, sbbox[3] + pad)
        print(
            f"[INFO] 探测到景 {args.from_scene.name} 范围 [{sbbox[0]:.4f}, {sbbox[1]:.4f}, {sbbox[2]:.4f}, {sbbox[3]:.4f}] "
            f"-> 外扩基准范围 [{padded[0]:.4f}, {padded[1]:.4f}, {padded[2]:.4f}, {padded[3]:.4f}]",
            flush=True,
        )
        cells = split_bbox_into_cells(padded, args.grid_deg)
    else:
        cells = split_bbox_into_cells(args.bbox, args.grid_deg)

    if args.max_cells is not None and args.max_cells > 0:
        cells = cells[: args.max_cells]

    out_root = args.output_dir.resolve()
    sub_folder = args.name.replace("_", "-")
    base_sub_dir = out_root / sub_folder
    tiles_dir = base_sub_dir / "tiles"
    staging_root = args.staging_dir.resolve() if args.staging_dir is not None else (base_sub_dir / ".staging")
    progress_json_path = base_sub_dir / "export_progress.json"
    vrt_path = out_root / f"{args.name}.vrt"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)

    num_workers = max(1, min(12, args.workers, len(cells)))
    cpu_cnt = os.cpu_count() or 8
    gdal_threads_per_worker = max(2, cpu_cnt // num_workers)

    tls = threading.local()
    active_sources = []
    src_lock = threading.Lock()

    def get_worker_source():
        src = getattr(tls, "source", None)
        if src is None:
            if args.ssh:
                src = RemoteSshSFileSource(args.ssh, args.sfile_dir, args.ssh_port)
            else:
                src = LocalSFileSource(args.sfile_dir)
            tls.source = src
            with src_lock:
                active_sources.append(src)
        return src

    total_cells = len(cells)
    t0 = time.time()
    stats_lock = threading.Lock()
    done_cells = 0
    exported_cogs = 0
    skipped_cells = 0
    empty_cells = 0
    written_bytes_total = 0
    zoom_hist: Counter = Counter()
    stop_due_to_disk = threading.Event()

    def save_progress_snapshot(status: str) -> None:
        elapsed = max(0.001, time.time() - t0)
        free_gb = shutil.disk_usage(out_root).free / (1024.0**3)
        rate_cells_per_s = done_cells / elapsed if done_cells > 0 else 0.0
        rem_cells = max(0, total_cells - done_cells)
        eta_min = (rem_cells / rate_cells_per_s / 60.0) if rate_cells_per_s > 1e-6 else None
        doc = {
            "status": status,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_cells": total_cells,
            "completed_cells": done_cells,
            "progress_pct": round(done_cells * 100.0 / max(1, total_cells), 2),
            "exported_cog_files": exported_cogs,
            "skipped_existing_cells": skipped_cells,
            "empty_cells": empty_cells,
            "written_gb": round(written_bytes_total / (1024.0**3), 3),
            "disk_free_gb": round(free_gb, 2),
            "zoom_distribution": {f"z{k}": v for k, v in sorted(zoom_hist.items(), reverse=True)},
            "elapsed_min": round(elapsed / 60.0, 2),
            "eta_min": round(eta_min, 1) if eta_min is not None else None,
            "vrt_path": str(vrt_path),
            "tiles_dir": str(tiles_dir),
        }
        tmp_p = progress_json_path.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_p.replace(progress_json_path)

    def process_one_cell(idx_and_cell: Tuple[int, Tuple[str, Tuple[float, float, float, float]]]) -> str:
        idx, (cell_tag, cbbox) = idx_and_cell
        if stop_due_to_disk.is_set():
            return "aborted_disk"

        free_gb = shutil.disk_usage(out_root).free / (1024.0**3)
        if free_gb < args.min_free_gb:
            stop_due_to_disk.set()
            return f"[DISK_GUARD] 剩余空间 {free_gb:.1f} GiB 低于安全阈值 {args.min_free_gb:.1f} GiB，暂停后续导出"

        if args.skip_existing:
            existing = find_existing_cell_outputs(tiles_dir, args.name, cell_tag)
            if existing:
                ex_bytes = sum(p.stat().st_size for p in existing)
                with stats_lock:
                    nonlocal done_cells, skipped_cells, written_bytes_total
                    done_cells += 1
                    skipped_cells += 1
                    written_bytes_total += ex_bytes
                return f"[{idx}/{total_cells}] 跳过已完成分幅 {cell_tag} ({len(existing)} 文件, {ex_bytes / 1024**2:.1f} MB)"

        # Clean up any partial quadrant leftovers for this cell before exporting
        for stale in tiles_dir.glob(f"{args.name}_z*_{cell_tag}*.tif"):
            if args.skip_existing and stale.stat().st_size > 1024:
                continue
            stale.unlink(missing_ok=True)

        source = get_worker_source()
        ct0 = time.time()

        # Determine sub-tasks: in adaptive mode, if cell is >= 0.8 deg wide and has z >= 16 data, split into 4 quadrants (0.5x0.5 deg)
        sub_jobs: List[Tuple[str, Tuple[float, float, float, float], int]] = []
        span_lon = cbbox[2] - cbbox[0]
        span_lat = cbbox[3] - cbbox[1]

        if args.adaptive_zoom:
            cov = source.probe_zoom_coverage(cbbox, args.zoom, min_fb)
            top_z = choose_adaptive_zoom(cov, args.zoom, min_fb, min_coverage_ratio=0.03)
            if top_z is None:
                with stats_lock:
                    nonlocal empty_cells
                    done_cells += 1
                    empty_cells += 1
                return f"[{idx}/{total_cells}] 空分幅跳过 {cell_tag}"

            if top_z >= 16 and span_lon >= 0.75 and span_lat >= 0.75:
                mx = 0.5 * (cbbox[0] + cbbox[2])
                my = 0.5 * (cbbox[1] + cbbox[3])
                quads = [
                    ("q0", (cbbox[0], cbbox[1], mx, my)),
                    ("q1", (mx, cbbox[1], cbbox[2], my)),
                    ("q2", (cbbox[0], my, mx, cbbox[3])),
                    ("q3", (mx, my, cbbox[2], cbbox[3])),
                ]
                for qname, qbox in quads:
                    qcov = source.probe_zoom_coverage(qbox, args.zoom, min_fb)
                    qz = choose_adaptive_zoom(qcov, args.zoom, min_fb, min_coverage_ratio=0.05)
                    if qz is not None:
                        sub_jobs.append((f"{cell_tag}_{qname}", qbox, qz))
            else:
                sub_jobs.append((cell_tag, cbbox, top_z))
        else:
            if args.zoom >= 16 and span_lon >= 0.75 and span_lat >= 0.75:
                mx = 0.5 * (cbbox[0] + cbbox[2])
                my = 0.5 * (cbbox[1] + cbbox[3])
                for qname, qbox in [
                    ("q0", (cbbox[0], cbbox[1], mx, my)),
                    ("q1", (mx, cbbox[1], cbbox[2], my)),
                    ("q2", (cbbox[0], my, mx, cbbox[3])),
                    ("q3", (mx, my, cbbox[2], cbbox[3])),
                ]:
                    sub_jobs.append((f"{cell_tag}_{qname}", qbox, args.zoom))
            else:
                sub_jobs.append((cell_tag, cbbox, args.zoom))

        cell_files_created = 0
        cell_bytes = 0
        zooms_used = []
        for sub_tag, sub_box, eff_z in sub_jobs:
            if stop_due_to_disk.is_set():
                break
            out_cog = tiles_dir / f"{args.name}_z{eff_z}_{sub_tag}.tif"
            if args.skip_existing and out_cog.is_file() and out_cog.stat().st_size > 1024:
                sz = out_cog.stat().st_size
                cell_files_created += 1
                cell_bytes += sz
                zooms_used.append(eff_z)
                continue
            nh, fh, _ = export_single_cell_cog(
                source=source,
                cell_bbox=sub_box,
                zoom=eff_z,
                min_fallback_zoom=min_fb,
                out_cog_path=out_cog,
                staging_root=staging_root,
                target_crs=args.target_crs,
                compress=args.compress,
                jpeg_quality=args.quality,
                gdal_threads=gdal_threads_per_worker,
            )
            if nh + fh > 0 and out_cog.is_file():
                sz = out_cog.stat().st_size
                cell_files_created += 1
                cell_bytes += sz
                zooms_used.append(eff_z)

        dt = time.time() - ct0
        need_vrt_refresh = False
        with stats_lock:
            nonlocal exported_cogs
            done_cells += 1
            if cell_files_created == 0:
                empty_cells += 1
            else:
                exported_cogs += cell_files_created
                written_bytes_total += cell_bytes
                for uz in zooms_used:
                    zoom_hist[uz] += 1
            if args.vrt_refresh_every > 0 and done_cells % args.vrt_refresh_every == 0:
                need_vrt_refresh = True
            cur_done = done_cells
            cur_gb = written_bytes_total / (1024.0**3)

        if need_vrt_refresh:
            all_now = sorted(tiles_dir.glob("*.tif"))
            if all_now:
                build_portable_vrt_atomic(vrt_path, all_now)
            save_progress_snapshot("running")

        z_desc = ",".join(f"z{z}" for z in sorted(set(zooms_used), reverse=True)) if zooms_used else "empty"
        return (
            f"[{cur_done}/{total_cells}] {cell_tag} -> {cell_files_created} COG ({z_desc}, "
            f"{cell_bytes / 1024**2:.1f} MB, {dt:.1f}s) | 累计 {cur_gb:.2f} GiB"
        )

    print(
        f"[INFO] 启动导出: 共 {total_cells} 个格网 | 最高级别 z={args.zoom} (自适应={args.adaptive_zoom}, 最低补洞 z={min_fb}) | "
        f"并发 workers={num_workers} (单 worker GDAL 线程={gdal_threads_per_worker}) | 输出 VRT={vrt_path}",
        flush=True,
    )
    save_progress_snapshot("starting")

    failed_cells = 0
    try:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = {pool.submit(process_one_cell, (i, c)): c[0] for i, c in enumerate(cells, start=1)}
            for fut in as_completed(futures):
                ctag = futures[fut]
                try:
                    msg = fut.result()
                    if msg != "aborted_disk":
                        print(msg, flush=True)
                except Exception as cell_exc:
                    failed_cells += 1
                    print(f"[ERROR] 分幅 {ctag} 导出异常已隔离跳过: {cell_exc}", flush=True)

        all_cogs = sorted(tiles_dir.glob("*.tif"))
        if all_cogs:
            build_portable_vrt_atomic(vrt_path, all_cogs)

        final_status = "paused_low_disk" if stop_due_to_disk.is_set() else "completed"
        save_progress_snapshot(final_status)
        shutil.rmtree(staging_root, ignore_errors=True)

        elapsed = time.time() - t0
        if all_cogs:
            print(
                f"\n[DONE] 状态={final_status} | 共汇总 {len(all_cogs)} 幅 COG (累计 {written_bytes_total / 1024**3:.2f} GiB, 耗时 {elapsed / 60.0:.1f} 分钟)",
                flush=True,
            )
            print(f"       基准虚拟镶嵌 VRT : {vrt_path}", flush=True)
            print(f"       实时进度元数据   : {progress_json_path}", flush=True)
        else:
            sys.stderr.write("[WARN] 目标范围内未命中任何有效瓦片，未生成 VRT。\n")
            return 2
    finally:
        for s in active_sources:
            s.close()

    return 0 if not stop_due_to_disk.is_set() else 3


if __name__ == "__main__":
    sys.exit(main())
