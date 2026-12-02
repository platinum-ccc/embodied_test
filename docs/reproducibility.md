# 可复现性

复现实验时固定：本仓库 Git commit、`third_party/LIBERO` commit、Conda environment 文件、`requirements.txt`、数据集下载日期/revision、完整 `config.yaml`、seed 和 checkpoint。每个 run 自动保存 Python、PyTorch、PyTorch CUDA build 和 GPU 名称。

复现命令使用原始 `outputs/<run>/config.yaml` 所引用的配置版本；然后运行相同的 `train.py` 命令。评测必须记录 task id、官方 evaluator 固定的 20 rollouts、模型 checkpoint 和 success rate。若升级依赖或数据，创建新的实验，不覆盖旧输出。
