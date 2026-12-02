# 数据集管理

第一阶段仅运行 `scripts/download_data/download_libero_spatial.sh`；脚本明确请求官方 LIBERO 的 Hugging Face 下载路径，目标为 `data/libero/libero_spatial`，若目录已存在则停止而不覆盖。`libero_object` 和 `libero_goal` 可复制该脚本并仅修改 suite 名称；不要默认下载 `libero_100`。

`configs/dataset/libero_spatial.yaml` 是数据元数据的唯一记录位置。下载成功后，将脚本写入的 ISO 时间填入 `download_date`；若官方发布 revision/hash 可获得，也填入 `revision`。这能避免“同名数据集不同内容”导致不可复现。HDF5 数据、校验信息和任何私有 demonstrations 不进 Git。
