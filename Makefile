# ==============================================================================
# Makefile for NVSHMEM Multi-Init & Team Buffer Visibility Tests
#
# 环境变量:
#   NVSHMEM_HOME  - NVSHMEM 安装路径 (必须设置)
#   MPI_HOME      - MPI 安装路径 (可选，默认使用 mpicxx 搜索路径)
#   CUDA_HOME     - CUDA 安装路径 (可选，默认 /usr/local/cuda)
#
# 使用:
#   make              - 编译所有测试
#   make test1        - 只编译 test_multi_init
#   make test2        - 只编译 test_team_buffer_visibility
#   make run_test1    - 编译并运行 test1 (需 4 GPU)
#   make run_test2    - 编译并运行 test2 (需 4 GPU)
#   make run_all      - 编译并运行所有测试
#   make clean        - 清理编译产物
# ==============================================================================

# ------- 路径配置 -------
CUDA_HOME  ?= /usr/local/cuda
NVSHMEM_HOME ?= $(error "请设置 NVSHMEM_HOME 环境变量，例如: export NVSHMEM_HOME=/path/to/nvshmem")

NVCC       := $(CUDA_HOME)/bin/nvcc
MPICXX     := $(shell which mpicxx 2>/dev/null || echo mpicxx)

# 自动检测 MPI 包含路径和库路径
MPI_CFLAGS  := $(shell $(MPICXX) --showme:compile 2>/dev/null || echo "-I/usr/include/mpi")
MPI_LDFLAGS := $(shell $(MPICXX) --showme:link 2>/dev/null || echo "-lmpi")

# ------- 编译选项 -------
# 根据你的 GPU 架构修改此处。常见值:
#   70 = V100, 80 = A100, 90 = H100/H200, 100 = B200
GPU_ARCH   ?= 80

NVCC_FLAGS := -std=c++17 \
              -arch=sm_$(GPU_ARCH) \
              -rdc=true \
              -I$(NVSHMEM_HOME)/include \
              -I$(CUDA_HOME)/include \
              $(MPI_CFLAGS)

LDFLAGS    := -L$(NVSHMEM_HOME)/lib -lnvshmem_host -lnvshmem_device \
              -L$(CUDA_HOME)/lib64 -lcudart -lcuda \
              $(MPI_LDFLAGS)

# ------- 目标 -------
TARGETS := test_multi_init test_team_buffer_visibility

.PHONY: all clean run_test1 run_test2 run_all test1 test2

all: $(TARGETS)

test1: test_multi_init
test2: test_team_buffer_visibility

test_multi_init: test_multi_init.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $< $(LDFLAGS)
	@echo "编译完成: $@"

test_team_buffer_visibility: test_team_buffer_visibility.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $< $(LDFLAGS)
	@echo "编译完成: $@"

# ------- 运行 -------
# 默认使用 4 个进程运行，可通过 NP=8 或 NP=16 修改
NP ?= 4

run_test1: test_multi_init
	@echo "===== 运行 test_multi_init (np=$(NP)) ====="
	mpirun -np $(NP) ./test_multi_init

run_test2: test_team_buffer_visibility
	@echo "===== 运行 test_team_buffer_visibility (np=$(NP)) ====="
	mpirun -np $(NP) ./test_team_buffer_visibility

run_all: run_test1 run_test2

# ------- 清理 -------
clean:
	rm -f $(TARGETS)
	@echo "清理完成"

# ------- 帮助 -------
help:
	@echo "NVSHMEM 单元测试 Makefile"
	@echo ""
	@echo "环境变量（运行前请先设置）:"
	@echo "  export NVSHMEM_HOME=/path/to/nvshmem"
	@echo "  export CUDA_HOME=/usr/local/cuda      (可选)"
	@echo ""
	@echo "编译:"
	@echo "  make              编译所有测试"
	@echo "  make test1        编译 test_multi_init"
	@echo "  make test2        编译 test_team_buffer_visibility"
	@echo ""
	@echo "运行（默认 4 进程，可用 NP=8 或 NP=16 修改）:"
	@echo "  make run_test1              运行多次 init 行为测试"
	@echo "  make run_test2              运行 team buffer 可见性测试"
	@echo "  make run_all                运行所有测试"
	@echo "  make NP=16 run_all          使用 16 GPU 运行所有测试"
	@echo ""
	@echo "清理:"
	@echo "  make clean"
