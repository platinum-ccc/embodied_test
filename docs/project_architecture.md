# 项目架构

`third_party/LIBERO` 是固定的上游依赖，不在此修改。`train.py`、`eval.py` 是唯一的第一阶段入口：它们读取组合 YAML、创建可追溯输出目录，并委托官方 LIBERO baseline。`src/` 只定义稳定边界：环境在 `envs/`、数据在 `datasets/`、模型在 `policies/`、训练在 `trainers/`、评测在 `evaluators/`。

新增模型只新增 `src/policies` 实现和 `configs/model` 配置；新增数据或环境类似。新增入口不应修改 LIBERO 或主入口，改为新增 trainer/evaluator 并由 YAML 选择。DDP、Slurm launcher 未来放在 `scripts/train/` 与 `configs/train/`。

目录约定：源码在 `src/`；上游在 `third_party/`；不可提交的 inputs 在 `data/`；稳定权重在 `checkpoints/`；运行日志在 `logs/`；每次完整运行证据在 `outputs/`。
