# BBBP 穿透性预测作业

本项目实现了基于 SMILES 字符序列的三类深度学习模型用于 BBBP 二分类预测：

- `RNNClassifier`：BiLSTM + Masked Mean Pooling
- `SelfAttentionClassifier`：Transformer Encoder + Attention Pooling（可解释）
- `SmilesGNNClassifier`：基于字符链图的消息传递 + 图读出

并提供：

- 5 折交叉验证（避免数据泄露：每折仅用训练子集构建词表）
- 指标输出：ROC-AUC、PR-AUC（含均值 ± 标准差）
- 训练日志与训练曲线图
- Attention 权重可视化与关键片段（2-gram/3-gram）统计

## 1. 环境准备

```bash
pip install -r requirements.txt
```

## 2. 训练与评估

在项目根目录运行：

```bash
python src/train_cv.py --csv_path BBBP.csv --model all --num_folds 5 --epochs 20
```

常用参数：

- `--model`: `rnn` / `attn` / `all`
- `--model`: `rnn` / `attn` / `gnn` / `all`
- `--seed`: 随机种子，默认 `42`
- `--max_len`: SMILES 最大长度，默认 `128`
- `--batch_size`: 默认 `64`
- `--epochs`: 默认 `20`

## 3. 输出文件说明

运行后输出到 `outputs/`：

- `run_config.json`：完整超参数
- `cv_metrics_all.csv`：每折指标明细
- `cv_summary.csv`：各模型 5 折均值 ± 标准差统计基础表
- `rnn/fold_k/`
  - `train_log.csv`
  - `training_curve.png`
  - `metrics.json`
- `attn/fold_k/`
  - `train_log.csv`
  - `training_curve.png`
  - `metrics.json`
  - `attention_example.png`（单样本 token 权重）
  - `top_fragments.csv`（高重要性片段）
- `gnn/fold_k/`
  - `train_log.csv`
  - `training_curve.png`
  - `metrics.json`

## 4. 可解释性说明

- RNN 更强调顺序依赖，适合捕获局部字符上下文。
- Self-Attention 具备全局感受野，能对远距离符号关系进行建模。
- 本实现通过 attention pooling 权重与关键片段统计给出字符级解释线索。

## 5. 报告建议

请参考 `report/作业报告模板.md`，补充：

- 数据划分与防泄露细节
- 5 折指标表格（均值 ± 标准差）
- 曲线图与注意力可视化图
- 生物学可解释性分析与模型对比结论
