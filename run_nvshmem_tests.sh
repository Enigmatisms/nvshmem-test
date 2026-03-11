#!/bin/bash
# ============================================================
# run_nvshmem_tests.sh
#
# 在多 node 集群上运行 NVSHMEM 单测。
# 每个 rank 的 stdout/stderr 输出到独立日志文件。
# ============================================================

set -euo pipefail

# ==================== 配置区 ====================

START_RANK=2
END_RANK=3          # 单 node 测试用 1，双 node 用 2
GPU_PER_NODE=8

TEST_DIR="/root/paddlejob/share-storage/gpfs/system-public/heqianyue/test_shmem/nvshmem_tests"
BUILD_DIR="${TEST_DIR}/build"
NVSHMEM_LIB_DIR="${BUILD_DIR}/nvshmem_build/src/extern_nvshmem-build/src/lib"

# 日志输出目录
LOG_BASE="${TEST_DIR}/logs"

# ==================== 节点筛选 ====================

nnodes=$PADDLE_TRAINERS_NUM
rank=$PADDLE_TRAINER_ID

if [[ $rank -lt $START_RANK || $rank -ge $END_RANK ]]; then
    echo "[Node $rank] Not in target range [$START_RANK, $END_RANK), exiting."
    exit 0
fi

rank=$((rank - START_RANK))
nnodes=$((END_RANK - START_RANK))
echo "[Node $rank/$nnodes] NVSHMEM test node selected."

# ==================== 环境变量 ====================

export LD_LIBRARY_PATH="${NVSHMEM_LIB_DIR}:${LD_LIBRARY_PATH:-}"

# ==================== 构建 host list ====================

if [[ $rank -ne 0 ]]; then
    echo "[Node $rank] Waiting for rank 0 to drive mpirun. Sleeping..."
    sleep 3600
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

echo "=== MPI host list: ${HOST_LIST} ==="

TOTAL_NP=$((nnodes * GPU_PER_NODE))
unset OMPI_MCA_orte_default_hostfile 2>/dev/null || true

# ==================== 运行函数 ====================

run_test() {
    local test_name="$1"
    local test_bin="$2"
    local np="$3"
    local log_dir="${LOG_BASE}/${test_name}"

    mkdir -p "$log_dir"

    echo ""
    echo "=========================================="
    echo "  Running ${test_name} (NP=${np})"
    echo "  Logs: ${log_dir}/rank_*.log"
    echo "=========================================="

    # 每个 rank 的输出重定向到独立文件
    mpirun -np "$np" \
        -H "$HOST_LIST" \
        --bind-to none \
        -x LD_LIBRARY_PATH \
        -x PATH \
        bash -c "
            RANK=\${OMPI_COMM_WORLD_RANK}
            exec ${test_bin} > ${log_dir}/rank_\${RANK}.log 2>&1
        "

    echo "  Done. Per-rank logs:"
    ls -1 "$log_dir"/rank_*.log 2>/dev/null | head -4
    echo "  ..."

    # 打印 PASS/FAIL 汇总（只看 rank 0）
    echo "  --- Rank 0 summary ---"
    grep -E 'PASS|FAIL|CONFIRMED|CORRUPTION|CONCLUSION|ERROR' "$log_dir/rank_0.log" 2>/dev/null || true
    echo ""
}

# ==================== 运行测试 ====================

run_test "test_multi_init"             "$BUILD_DIR/test_multi_init"             "$TOTAL_NP"
run_test "test_team_buffer_visibility" "$BUILD_DIR/test_team_buffer_visibility" "$TOTAL_NP"
run_test "test_bootstrap_lock"         "$BUILD_DIR/test_bootstrap_lock"         "$TOTAL_NP"

echo ""
echo "========== ALL NVSHMEM TESTS DONE =========="
echo "Full logs at: ${LOG_BASE}/"
