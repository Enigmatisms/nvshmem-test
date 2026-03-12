#!/bin/bash
# ============================================================
# run_nvshmem_tests.sh
#
# 在多 node 集群上运行 NVSHMEM 单测。
# 跑完后自动按 rank 拆分日志到独立文件。
# ============================================================

set -euo pipefail

# ==================== 配置区 ====================

START_RANK=2
END_RANK=4
GPU_PER_NODE=8

TEST_DIR="/root/paddlejob/share-storage/gpfs/system-public/heqianyue/test_shmem/nvshmem_tests"
BUILD_DIR="${TEST_DIR}/build"
NVSHMEM_LIB_DIR="${BUILD_DIR}/nvshmem_build/src/extern_nvshmem-build/src/lib"
LOG_BASE="${TEST_DIR}/logs"

# ==================== 节点筛选 ====================

nnodes=$PADDLE_TRAINERS_NUM
rank=$PADDLE_TRAINER_ID

if [[ $rank -lt $START_RANK || $rank -ge $END_RANK ]]; then
    exit 0
fi

rank=$((rank - START_RANK))
nnodes=$((END_RANK - START_RANK))

# ==================== 环境变量 ====================

export LD_LIBRARY_PATH="${NVSHMEM_LIB_DIR}:${LD_LIBRARY_PATH:-}"

# ==================== 构建 host list ====================

if [[ $rank -ne 0 ]]; then
    sleep 300
    exit 0
fi

PLATFORM_HOSTFILE="/root/paddlejob/workspace/hostfile"
if [[ ! -f "$PLATFORM_HOSTFILE" ]]; then
    echo "ERROR: hostfile not found at $PLATFORM_HOSTFILE"
    exit 1
fi

HOST_LIST=""
for ((i = START_RANK; i < END_RANK; i++)); do
    line=$((i + 1))
    host=$(sed -n "${line}p" "$PLATFORM_HOSTFILE" | awk '{print $1}')
    if [[ -n "$HOST_LIST" ]]; then
        HOST_LIST="${HOST_LIST},${host}:${GPU_PER_NODE}"
    else
        HOST_LIST="${host}:${GPU_PER_NODE}"
    fi
done

TOTAL_NP=$((nnodes * GPU_PER_NODE))
unset OMPI_MCA_orte_default_hostfile 2>/dev/null || true

echo "=== Host: ${HOST_LIST}, NP=${TOTAL_NP} ==="

# export NVSHMEM_DEBUG=DEBUG

# ==================== 运行 + 拆日志 ====================

run_test() {
    local name="$1"
    local bin="$2"
    local np="$3"
    local dir="${LOG_BASE}/${name}"
    local mixed="${dir}/all.log"

    mkdir -p "$dir"

    echo ""
    echo "=========================================="
    echo "  ${name} (NP=${np})"
    echo "=========================================="

    mpirun -np "$np" -H "$HOST_LIST" --bind-to none \
        -x LD_LIBRARY_PATH -x PATH \
        "$bin" 2>&1 | tee "$mixed"

    # 按 rank 拆分
    for ((r = 0; r < np; r++)); do
        grep "\[Rank ${r}\]" "$mixed" > "${dir}/rank_${r}.log" 2>/dev/null || true
    done
    echo "  Logs: ${dir}/rank_*.log"
}

# --- Dual-Library 共存测试（模拟 FlashMask + DeepEP）---
# 需要 >= 8 PE，lib_a 用 per-node world，lib_b 用 4-PE world
DUAL_LIB_BIN="$BUILD_DIR/dual_lib_test/test_dual_lib"
DUAL_LIB_DIR="$BUILD_DIR/dual_lib_test"

DLOPEN_BIN="$BUILD_DIR/dual_lib_test/test_dlopen"
if [[ -f "$DUAL_LIB_BIN" ]]; then
    # 确保运行时能找到 lib_a.so / lib_b.so
    export LD_LIBRARY_PATH="${DUAL_LIB_DIR}:${LD_LIBRARY_PATH:-}"
    # run_test "test_dual_lib" "$DUAL_LIB_BIN" "$TOTAL_NP"
    run_test "test_dlopen" "$DLOPEN_BIN" "$TOTAL_NP"
else
    echo ""
    echo "  SKIP: test_dual_lib (binary not found at $DUAL_LIB_BIN)"
fi

# run_test "test_multinode_team_comm"    "$BUILD_DIR/test_multinode_team_comm"    "$TOTAL_NP"
# run_test "test_expand_failure"     "$BUILD_DIR/test_expand_failure"         "$TOTAL_NP"

echo ""
echo "========== ALL DONE =========="
echo "Logs: ${LOG_BASE}/"
