# 训练和评测

在根目录、已激活环境且下载数据后执行：

```bash
python train.py --config configs/experiment/libero_spatial_baseline.yaml
python eval.py --config configs/experiment/libero_spatial_baseline.yaml --checkpoint outputs/<run>/checkpoint_last.pt
```

第一阶段训练由官方 `bc_rnn_policy` + `base` 算法执行。`train.epochs: 1` 是 smoke-test 预算，不代表有效策略；正式训练只在 YAML 中提高 epoch、调整 batch size 和学习率。评测包装官方 evaluator，当前官方实现固定 20 并行 rollouts；配置中的 `eval.episodes` 必须保持 20，除非后续实现本地 evaluator。

初始配置固定 `train.num_workers: 0`。LIBERO 的入口显式使用 Python `spawn`，而其 HDF5-backed dataset 不能被 pickle 给 DataLoader 子进程；设置为 4 会触发 `TypeError: h5py objects cannot be pickled`。这不是 GPU 或数据集损坏。后续若实现可安全重开的 dataset loader，才评估提升 worker 数。

官方 `Sequential` 算法还将 `persistent_workers=True` 写死，PyTorch 不允许它与 `num_workers=0` 组合。本项目通过 `scripts/train/launch_libero_baseline.py` 在进程启动时仅替换该导入引用：worker 为 0 时设为 `False`。这是项目层兼容适配，不改动 `third_party/LIBERO`；该适配仅面向第一阶段官方 baseline。

评测同样需要项目离线 BERT 缓存；入口会预检缓存、强制 Transformers 离线模式，并从每次 run 的 `bert` 链接读取它。官方 standalone evaluator 硬编码一次创建 20 个 EGL context，可能在共享 headless GPU 上产生 `EGL_BAD_ALLOC`。项目外部 launcher 在内存中将该数量替换为 `eval.parallel_envs`，默认 1；不修改上游文件。官方代码即使只有一个环境也会创建子进程；当 `parallel_envs: 1` 时，launcher 改用 LIBERO 的 `DummyVectorEnv` 在主进程运行，避开子进程 EGL context 创建问题。该 evaluator 一次只执行每个并行环境的一条 rollout，因此初期要求 `eval.episodes == eval.parallel_envs`。在 GPU 空闲时可逐步尝试 2、4、8，且每次保持两者相等。顺序 baseline 的 `checkpoint_last.pt` 对应最后学习的 task 9，所以默认 `eval.load_task: 9`；评测入口会校验传入 checkpoint 与官方对应 `task{load_task}_model.pth` 的 SHA-256，避免参数看似生效但上游 evaluator 实际加载了另一个 checkpoint。

终端不应被视为唯一结果。success rate 会被官方 evaluator 打印到 `eval.log`，并生成 `eval_results.json`；视频复制到 `videos/`。若没有 checkpoint 或评测失败，请反馈 `train.log` 或 `eval.log`，以及对应的 `config.yaml`。
