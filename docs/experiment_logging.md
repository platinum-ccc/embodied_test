# 实验输出规范

每次运行创建不可覆盖目录 `outputs/YYYY-MM-DD_HH-MM_<name>_seed<N>/`，内容包括：解析后的 `config.yaml`、`train.log`、`metrics.csv`、`environment_info.txt`、根仓库和 LIBERO 的 commit、官方运行目录 `libero_runs/`、`checkpoint_last.pt`、`checkpoint_best.pt`（phase 1 中两者都指向最后一个官方 checkpoint）。评测会追加 `eval.log`、`eval_results.json`、`videos/`。

官方 LIBERO 的 `experiments/` 子目录也保留在每次 run 内；`checkpoints/<run>/` 保存 checkpoint 副本，方便保留模型；`logs/` 为未来集中式日志预留。所有输出必须带实验名、seed、数据集元数据和配置快照；不可只依赖 W&B 或终端文字。
