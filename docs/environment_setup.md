# 环境安装与 headless 渲染

在 `/home/yyb/embodied_lab` 根目录运行 README 的三条安装命令。它们创建 Python 3.10、PyTorch 2.1/CUDA 12.1 的独立 Conda 环境；不需要本机 `nvcc`，也不会升级 NVIDIA 驱动或系统 CUDA。脚本拒绝覆盖已有 `third_party/LIBERO`。

若 `conda env create` 已创建环境但在 pip 阶段报 `egl_probe` 的 `CMake must be installed`，不要删除或重建环境。更新本仓库的 `environment.yml` 后，在根目录执行：

```bash
conda env update -n libero-lab -f environment.yml
conda activate libero-lab
```

这会在已有环境中补装 Conda 提供的 `cmake`，然后重新执行未完成的 pip 依赖安装；不会触碰 base 环境或系统软件。若随后报编译器或 EGL 库错误，请反馈完整的新日志，不要使用 `sudo apt install`。

LIBERO 官方依赖固定 `robosuite==1.4.0`，但它只声明 MuJoCo 的最低版本；若 pip 自动安装 MuJoCo 3.x，会在环境构建时出现 `get_joint_qpos_addr` 的 `AssertionError`。本项目将其明确固定为 `mujoco==2.3.7`。对已创建环境，用下面的 pip 命令降级该单一包，不需要重建 Conda 环境。

`wandb==0.13.1` 会导入 `pkg_resources`，而新版 setuptools 已移除它。因此项目固定 `setuptools<81`；这是兼容旧版 LIBERO 日志依赖的临时约束，不影响系统 Python。

## 服务器离线时的 BERT 缓存

官方 LIBERO baseline 默认需要 `bert-base-cased` 为 10 条任务语言生成 embedding。服务器没有 Hugging Face 网络时，在**本机**创建 Python 3.10 临时环境，安装 `torch` 与严格匹配的 `transformers==4.21.1`，然后在本项目根目录执行：

```bash
python scripts/download_data/download_bert_base_cased_local.py
tar -czf bert-base-cased-transformers-4.21.1.tar.gz -C assets/hf bert-base-cased-transformers-4.21.1
```

上传压缩包到服务器项目根目录后，由你在服务器执行（只新建 `assets/hf/`，不覆盖已存在缓存）：

```bash
mkdir -p assets/hf
tar -xzf bert-base-cased-transformers-4.21.1.tar.gz -C assets/hf
```

训练入口在启动前使用 `local_files_only=True` 验证该缓存，并设置离线变量。它创建每个 run 的 `bert` 符号链接，让不修改的 LIBERO 上游代码使用共享缓存；缓存不提交 Git。

运行前需激活 `libero-lab`。安装脚本把 LIBERO 路径写到项目私有 `.runtime/libero/config.yaml`，并通过 `LIBERO_CONFIG_PATH` 使用它，避免写入 `~/.libero`。该运行时配置含绝对路径且不会提交 Git。

部分 LIBERO 提交的外层 `libero/` 是 namespace package，新版 pip 的 editable 安装可能显示成功但 `import libero` 失败。本项目脚本会显式设置 `PYTHONPATH=/home/yyb/embodied_lab/third_party/LIBERO`，无需改动上游源码。手动测试时也应先设置该变量。

无显示器服务器使用：

```bash
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=0
export CUDA_VISIBLE_DEVICES=0
```

先运行 `bash scripts/setup/check_env.sh`。若 EGL smoke test 失败，反馈完整输出、`ldconfig -p | grep -E 'libEGL|libGL|libOSMesa'`、`nvidia-smi`。不要自行 apt 安装；无 sudo 时可评估 Conda `mesa-libegl-cos7-x86_64`/OSMesa 作为备选，但优先修复 EGL。OSMesa 是 CPU 渲染回退，速度会明显较慢。`ffmpeg` 已在 Conda environment 定义，用于视频编码。
