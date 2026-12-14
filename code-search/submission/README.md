# 成员 B · Java 代码搜索交付说明

本目录包含在 `java_clean_v1` 上微调的 CodeBERT 和 CodeT5 Encoder。两个模型均联合编码查询和候选代码，对有效 Token 的表示取平均，通过二分类层计算匹配概率并排序。

| 文件或目录 | 用途 |
|---|---|
| `checkpoints/{codebert,codet5}/best_model.pt` | 两个模型的完整微调权重，均按最低验证损失选取第 1 轮 |
| 同目录的 `metrics.json` | 每轮训练损失、验证损失、准确率与训练配置 |
| `model_configs/`、`scripts/frozen_model.py` | 对应的模型配置、分词器及权重加载函数 |
| `scripts/evaluate_retrieval.py` | 固定验证池的打分、排序、MRR、Recall@1/5/10 与测速 |
| `validation_retrieval/pool.json`、`summary.json` | 实验所用的验证池及原始 GPU 结果 |
| `dataset/valid.txt`、`dataset/test.jsonl` | 清理后的验证配对及正式测试源记录 |
| `test_set/` | 正式测试的查询、候选代码、逐查询候选行索引、构建清单和校验记录。读取顺序与索引含义见 manifest.json |
| `frozen_config.json` | 选定模型的 SHA-256、输入长度、推理精度及固定参数 |
| `scripts/clean_data.py`、`build_test_set.py`、`train.py`、`train_gpu.py` | 清理、构建候选集及训练的来源脚本。复用时需指定本机数据、预训练模型和输出路径 |
| `cleaning_summary.json` | 数据来源、清理规则、样本数和文件哈希 |

数据文件保存在本地。复现时可将固定验证池放到 `validation_retrieval/pool.json`，或在下方命令中将 `--pool-file validation_retrieval/pool.json` 换成 `--valid-file 清理后的验证集路径 --size 100 --seed 42`。正式测试数据和候选矩阵也由运行者在本地准备。

## 复现小规模验证检索

在仓库根目录使用 Git LFS 下载权重，再进入交付目录。在 Python 环境中安装与设备匹配的 PyTorch（原 GPU 环境为 PyTorch 2.8.0+cu128），随后运行以下命令。

```sh
git lfs install
git lfs pull
cd code-search/submission
python -m pip install -r requirements-gpu.txt
python scripts/evaluate_retrieval.py --models-dir model_configs --checkpoints-dir checkpoints --pool-file validation_retrieval/pool.json --device cuda --batch-size 32 --threads 8 --output-dir outputs/validation
```

使用 CPU 时将 `--device cuda` 改为 `--device cpu`。每次指定新的输出目录。评测采用 FP32、查询与代码合计最多 128 Token。归档报告中的绝对路径记录当时的运行位置。

| 0% 删除，100 条验证查询共享 100 段候选代码 | MRR | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|
| CodeBERT | 0.9466 | 92% | 98% | 98% |
| CodeT5 Encoder | 0.9559 | 94% | 98% | 98% |

正式测试集已固定 24,921 条查询，每条 1,000 个候选。逐查询候选矩阵需要单独的评测入口。正式测试集的 0% 基线和接入成员 A 算法后的 10%～50% 对比仍待完成。
