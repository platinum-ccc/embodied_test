# 扩展计划

第二阶段可先增加 `bc_transformer_policy`（仅改 `configs/model`）；Diffusion Policy、OpenVLA、Octo、LeRobot 应各自实现 `PolicyModel`，不可散落在入口脚本中。RLDS、LeRobotDataset、HDF5 自定义数据分别实现 `DatasetLoader`；ManiSkill、RLBench、RoboMimic 环境分别实现 `EnvWrapper`。

单卡验证稳定后，再为 trainer 增加 torchrun/DDP launcher 和 Slurm 提交脚本。资源数、rank、通信后端和 checkpoint 策略都必须位于 YAML/launcher 参数，不能写死在模型实现。每项外部工具链应有单独 Conda lock/兼容矩阵，避免污染已验证的 LIBERO 环境。
