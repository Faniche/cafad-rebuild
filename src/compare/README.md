# CAFAD 论文对比方法

本目录按 Table 3 和 Fig. B2 中保留的结果整理。每种方法在同一天只使用一套设置。日期来自输入清单中的 `dataset_id`，具体对应关系见 [training.py](training.py) 的 `TABLE_3` 和 `FIG_B2`。

| 论文方法 | 命令行标识 | 5 月 21 日 · Table 3 | 5 月 22–27 日 · Fig. B2 |
|---|---|---|---|
| Nearest context | `nearest_context` | 最近正常簇中心距离，无分类损失 | 同左 |
| Window pooling | `phase_pooling` | 航班标签，加权 BCE | 同左 |
| LSTM | `lstm` | 末点，加权 BCE | 末点，普通 BCE |
| CNN–LSTM | `cnn_lstm` | 末点，加权 BCE | 末点，普通 BCE |
| TimesNet | `timesnet` | 末点，加权 BCE | 同左 |
| TimeMixer | `timemixer` | 任意点，加权 BCE | 末点，加权 BCE |
| TSMixer | `tsmixer` | 末点，加权 BCE | 末点，普通 BCE |
| CTranATD | `ctranatd` | 任意点，加权 BCE | 同左 |
| Standard cross-attention | `standard_cross_attention` | 任意点，加权 BCE | 同左 |
| Cluster-wise cross-attention | `candidate_attention` | 任意点，加权 BCE | 同左 |

末点取窗口内最后一条有效报文的标签。任意点表示只要窗口中有一条有效报文标为异常，整个窗口就取正类。Window pooling 对整条航班内的窗口分数取最大值，再计算航班损失。加权二元交叉熵（BCE）的正类权重为训练负例数除以正例数，Window pooling 按航班计数，其他分类器按窗口计数。

## 运行

按[根目录说明](../../README.md)安装依赖并设置 `.env`。为对应日期准备 [oof24_inputs.json](../../configs/oof24_inputs.json) 中 `m21` 至 `m27` 的修复状态清单、关联上游清单和 Parquet 表。保留清单所在目录名（如 `observed-high3-21`），以免与同日重复划分或飞机留出混用。原始 CSV 需先预处理和划分。以下命令在项目根目录运行，输出目录必须尚不存在。

```bash
python -m src.compare.main \
  --inject-manifest data/4_inject/adsbrawdata_0521_repair_labels_first_ms/observed-high3-21/manifest.json \
  --output data/analysis/baselines_m21 --device cuda:0 --console
```

默认运行十种方法。只运行其中几种时可追加 `--methods lstm cnn_lstm`。可通过 `--device cpu` 或 `--device cuda:0,cuda:1` 选择设备。每次只处理一天，逐日独立训练和校准。此处整合了分批实验的配置，不含原机器上的队列和 CUDA Graph 加速脚本，硬件和数值实现差异可能影响结果。

## 输入和评估

- [data.py](data.py) 按航班独立切窗。每窗 16 条报文，名义步长 8，末窗对齐末条报文。短航班重复最后一条报文补齐。六个输入字段依次是地速、几何高度、气压高度、航迹角、经度和纬度。只用正常训练航班的有效窗口位置估计均值和标准差。
- 固定种子 42、隐藏宽度 32、批量 256、训练 8 轮。每轮使用全部训练窗口。Window pooling 保持航班完整，超长航班单独处理。两种注意力对照按航班分折构建正常参考库，训练时排除当前目标所在折。
- [reporting.py](reporting.py) 对同一航班的窗口得分取最大值。航班真值来自整条轨迹的标记。使用正常验证航班在 5% 误报预算下定阈，测试得分严格大于阈值才报警。测试集实际误报率可以超过 5%。
- `configuration.json` 记录输入、分区计数、训练设置和归一化参数，`windows.parquet` 存放窗口边界及标签，`comparison.parquet` 汇总航班指标。各方法的 `seed_42/<方法标识>/` 下保存窗口分数、航班分数、指标和可训练模型的权重。
