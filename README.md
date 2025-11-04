## C++ 实现（OSQP-Eigen）

本目录包含对项目中轨迹/参数平滑优化的 C++ 版本实现：

- 目标函数采用“数据一致性项为 L2 范数，其余正则项为 L1 范数”的混合范数模型。
- 使用 OSQP-Eigen 进行二次规划（QP）求解。
- 提供命令行工具，输入 CSV 轨迹，输出平滑后的 CSV。

### 优化模型

对长度为 N 的一维序列 `x` 与观测 `y`，最小化：

0.5 * ||x − y||_2^2 + λ1 * ||D1 x||_1 + λ2 * ||D2 x||_1

其中 D1 为一阶差分，D2 为二阶差分。通过辅助变量将 L1 转换为线性约束并交由 OSQP 解：

min  0.5 * x^T I x − y^T x + λ1 1^T u + λ2 1^T v
subject to  −u ≤ D1 x ≤ u,  −v ≤ D2 x ≤ v,  u ≥ 0, v ≥ 0

对多维（例如多参数/多通道）数据，逐通道独立求解。

### 依赖

- C++17 或更高
- CMake ≥ 3.14
- Eigen3
- OSQP 与 OSQP-Eigen

安装（Ubuntu 示例）：

```bash
sudo apt update
sudo apt install cmake libeigen3-dev

# 安装 OSQP
git clone --recursive https://github.com/osqp/osqp.git
cd osqp
mkdir build && cd build
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release ..
ninja
sudo ninja install

# 安装 OSQP-Eigen
cd ~
git clone https://github.com/robotology/osqp-eigen.git
cd osqp-eigen
mkdir build && cd build
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release ..
ninja
sudo ninja install
```

Windows/MSVC 可用 vcpkg 安装：

```bash
vcpkg install osqp:x64-windows osqp-eigen:x64-windows eigen3:x64-windows
```

然后在配置 CMake 时指定 `-DCMAKE_TOOLCHAIN_FILE` 为 vcpkg 的 toolchain 文件。

### 构建

```bash
cd cpp_osqp
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j
```

如使用 vcpkg：

```bash
cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE="<vcpkg-root>/scripts/buildsystems/vcpkg.cmake" ..
cmake --build . -j
```

### 运行

```bash
./mixed_norm_smoother_cli \
  --input path/to/input.csv \
  --output path/to/output.csv \
  --lambda1 2.0 \
  --lambda2 5.0 \
  --order 2
```

CSV 格式：每行一个时间步；列为多通道/多参数（例如轨迹 x、y，或单应矩阵参数等）。程序将对每一列独立平滑。

参数：
- `--lambda1`：一阶差分 L1 系数（稀疏/总变差）
- `--lambda2`：二阶差分 L1 系数（平滑/曲率）
- `--order`：选择使用一阶(1)或二阶(2)正则，或两者都用（默认 2，且当提供 λ1 和 λ2>0 时两者同时生效）

### 与原项目衔接

该工具专注于优化器实现（首项 L2、其余 L1）。将原始 Python 流程中得到的轨迹/参数（如摄像机路径或单应矩阵参数）导出为 CSV 后，用本工具平滑，再读回应用到稳定化后处理即可。


