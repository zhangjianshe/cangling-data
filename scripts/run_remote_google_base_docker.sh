#!/usr/bin/env bash
# run_remote_google_base_docker.sh
# 在远端存储服务器 (默认 root@192.168.3.235) 上基于 harbor.cangling.cn:22002/cangling/gdal-base:v4.2.37 容器
# 直接本地读取 /mnt/cangling/sfile/google/2024 (.s 瓦片库)，使用 /dev/shm 内存盘高速生成全国 google_base (COG + VRT)，
# 并持续增量 rsync 同步回本机 /zjs/satway/cangling-base-data/ref/ 目录。

set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:-root@192.168.3.235}"
REMOTE_SFILE_DIR="${REMOTE_SFILE_DIR:-/mnt/cangling/sfile/google/2024}"
REMOTE_OUT_DIR="${REMOTE_OUT_DIR:-/mnt/cangling/sfile/google-base-ref}"
GDAL_BASE_IMAGE="${GDAL_BASE_IMAGE:-harbor.cangling.cn:22002/cangling/gdal-base:v4.2.37}"
CONTAINER_NAME="${CONTAINER_NAME:-cangling-google-base-exporter}"
LOCAL_REF_DIR="${LOCAL_REF_DIR:-/zjs/satway/cangling-base-data/ref}"
MAX_ZOOM="${MAX_ZOOM:-16}"
WORKERS="${WORKERS:-6}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPORTER_PY="${SCRIPT_DIR}/export_google_base.py"
TILES_LIST="/zjs/satway/cangling-base-data/dem/china-cop30/selected_tiles.txt"

ACTION="${1:-start-and-sync}"

sync_once() {
    mkdir -p "${LOCAL_REF_DIR}/google-base/tiles"
    local avail_kb
    avail_kb="$(df -Pk "${LOCAL_REF_DIR}" | awk 'NR==2 {print $4}')"
    if [[ -n "${avail_kb}" && "${avail_kb}" -lt $((60 * 1024 * 1024)) ]]; then
        echo "[WARN] 本机 ${LOCAL_REF_DIR} 剩余空间不足 60 GiB，暂停向本机同步分幅文件（远端生成继续保留在 ${REMOTE_OUT_DIR}）。"
        return 0
    fi
    rsync -a --partial \
        --exclude='.staging*' \
        --exclude='*.part.tif*' \
        --exclude='.*.tmp.vrt' \
        --exclude='export_google_base.py' \
        --exclude='selected_tiles.txt' \
        "${REMOTE_HOST}:${REMOTE_OUT_DIR}/" "${LOCAL_REF_DIR}/"
}

start_remote() {
    echo "[1/3] 同步导出脚本与中国陆域 1,131 幅格网清单至 ${REMOTE_HOST}:${REMOTE_OUT_DIR} ..."
    ssh -o BatchMode=yes "${REMOTE_HOST}" "mkdir -p '${REMOTE_OUT_DIR}/google-base/tiles'"
    scp -q "${EXPORTER_PY}" "${REMOTE_HOST}:${REMOTE_OUT_DIR}/export_google_base.py"
    if [[ -f "${TILES_LIST}" ]]; then
        scp -q "${TILES_LIST}" "${REMOTE_HOST}:${REMOTE_OUT_DIR}/selected_tiles.txt"
    fi

    # 若本机已有部分提前生成的分幅，先推向远端复用避免重复导出
    if compgen -G "${LOCAL_REF_DIR}/google-base/tiles/*.tif" > /dev/null; then
        rsync -a --ignore-existing "${LOCAL_REF_DIR}/google-base/tiles/" "${REMOTE_HOST}:${REMOTE_OUT_DIR}/google-base/tiles/"
    fi

    echo "[2/3] 在 ${REMOTE_HOST} 上启动 ${GDAL_BASE_IMAGE} 后台导出容器 (${CONTAINER_NAME}) ..."
    ssh -o BatchMode=yes "${REMOTE_HOST}" "
        if docker ps -q -f name='^/${CONTAINER_NAME}$' | grep -q .; then
            echo '远端容器 ${CONTAINER_NAME} 已在运行中，跳过重复创建。'
        else
            docker rm -f '${CONTAINER_NAME}' >/dev/null 2>&1 || true
            docker run -d \
                --name '${CONTAINER_NAME}' \
                --shm-size=16g \
                -v '${REMOTE_SFILE_DIR}:/sfile:ro' \
                -v '${REMOTE_OUT_DIR}:/out' \
                '${GDAL_BASE_IMAGE}' \
                bash -lc '
                    set -euo pipefail
                    apt-get update -qq
                    apt-get install -y -qq --no-install-recommends libpython3-stdlib python3-pil python3-numpy >/dev/null
                    exec python3 -u /out/export_google_base.py \
                        --sfile-dir /sfile \
                        --preset china-land \
                        --tiles-list /out/selected_tiles.txt \
                        --zoom ${MAX_ZOOM} \
                        --adaptive-zoom \
                        --workers ${WORKERS} \
                        --staging-dir /dev/shm/gb_staging \
                        --output-dir /out \
                        --vrt-refresh-every 15 \
                        --min-free-gb 120 \
                        --skip-existing
                '
        fi
    "
}

watch_and_sync() {
    echo "[3/3] 启动增量 rsync 同步循环 (${REMOTE_HOST}:${REMOTE_OUT_DIR} -> ${LOCAL_REF_DIR}) ..."
    while true; do
        RUNNING="$(ssh -o BatchMode=yes "${REMOTE_HOST}" "docker inspect -f '{{.State.Running}}' '${CONTAINER_NAME}' 2>/dev/null || echo false")"
        sync_once || true
        if [[ -f "${LOCAL_REF_DIR}/google-base/export_progress.json" ]]; then
            python3 - "${LOCAL_REF_DIR}/google-base/export_progress.json" <<'PY' || true
import json, sys
p = json.load(open(sys.argv[1]))
print(
    f"[SYNC] 进度 {p.get('completed_cells')}/{p.get('total_cells')} ({p.get('progress_pct')}%) | "
    f"已生成 {p.get('exported_cog_files')} 幅 COG ({p.get('written_gb')} GiB) | "
    f"级别分布 {p.get('zoom_distribution')} | 预计剩余 {p.get('eta_min')} 分钟",
    flush=True,
)
PY
        fi
        if [[ "${RUNNING}" != "true" ]]; then
            echo "[DONE] 远端容器 ${CONTAINER_NAME} 已结束运行，执行最终完整同步与本地 VRT 重建..."
            sync_once
            if compgen -G "${LOCAL_REF_DIR}/google-base/tiles/*.tif" > /dev/null; then
                (
                    cd "${LOCAL_REF_DIR}"
                    find google-base/tiles -maxdepth 1 -type f -name "*.tif" | sort > /tmp/local_gb_vrt_list.txt
                    gdalbuildvrt -q -resolution highest -overwrite -input_file_list /tmp/local_gb_vrt_list.txt .google_base.tmp.vrt
                    mv -f .google_base.tmp.vrt google_base.vrt
                    rm -f /tmp/local_gb_vrt_list.txt
                )
            fi
            EXIT_CODE="$(ssh -o BatchMode=yes "${REMOTE_HOST}" "docker inspect -f '{{.State.ExitCode}}' '${CONTAINER_NAME}' 2>/dev/null || echo 0")"
            echo "[COMPLETE] 远端容器退出码=${EXIT_CODE}，本机基准 VRT 已就绪: ${LOCAL_REF_DIR}/google_base.vrt"
            exit "${EXIT_CODE}"
        fi
        sleep 20
    done
}

case "${ACTION}" in
    start-only)
        start_remote
        ;;
    sync-only)
        watch_and_sync
        ;;
    status)
        ssh -o BatchMode=yes "${REMOTE_HOST}" "docker ps -a -f name='^/${CONTAINER_NAME}$' && docker logs --tail 25 '${CONTAINER_NAME}' 2>&1 && cat '${REMOTE_OUT_DIR}/google-base/export_progress.json' 2>/dev/null || true"
        ;;
    start-and-sync|*)
        start_remote
        watch_and_sync
        ;;
esac
