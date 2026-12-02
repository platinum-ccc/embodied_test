# embodied_lab

一个可扩展的具身智能实验项目。第一阶段只验证 LIBERO 官方 BC-RNN baseline：`libero_spatial` 数据读取、最小训练、success rate 评测、checkpoint、日志及 rollout video。LIBERO 上游源码保持在 `third_party/LIBERO`，本仓库不修改它。

## 前提与安装

需要你在 Linux 服务器、仓库根目录执行（不需要 sudo）：

```bash
conda env create -f environment.yml
conda activate libero-lab
bash scripts/setup/install_libero.sh
bash scripts/setup/check_env.sh
```

预期：最后一条显示 PyTorch CUDA 可用、`robosuite`/`libero` 可导入，且 `LIBERO EGL smoke test: PASS`。失败时不要自行替换版本；反馈完整输出和日志。

## 数据、训练、评测

```bash
bash scripts/download_data/download_libero_spatial.sh
python train.py --config configs/experiment/libero_spatial_baseline.yaml
python eval.py --config configs/experiment/libero_spatial_baseline.yaml --checkpoint outputs/<run>/checkpoint_last.pt
```

第一条下载命令仅下载 `libero_spatial`。无 Hugging Face 网络的服务器还必须先按 `docs/environment_setup.md` 上传 `bert-base-cased` 离线缓存。训练和评测前可用 `nvidia-smi` 选择空闲 GPU，并在 YAML 修改 `train.gpu_id`（同时设置 `env.egl_device_id`）。输出位于 `outputs/<run>/`；长期 checkpoint 副本位于 `checkpoints/<run>/`。数据和产物被 `.gitignore` 排除。

更多操作说明见 `docs/`，特别是无显示器 EGL 失败时的 [environment setup](docs/environment_setup.md)。
