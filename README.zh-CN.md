# 面向多模态情感分析的预训练语言模型可逆权重编程

[English](README.md) · [原生图文实验](native/README.zh-CN.md) · [受控实验](followup/README.md) · [结果索引](native/results.md) · [数据与权重清单](docs/inputs.md) · [运行环境](docs/experiments.md) · [提示词](docs/prompts.md) · [方法](docs/method.md)

**能否只恢复一项情感分数，同时保留另一项变化？** 受控实验将已知情感规则写入预训练编码器的前馈单元。原生图文实验改写 Qwen3-VL 末层的已有输出列，拟合替换或移除图像引起的两项分数变化。两条路线均无需对预训练模型反向传播。

**v1.5.0** 导出全部 11 张正文表。新增的[表 VII 和表 IX](native/results.md)分别报告按重复组重拟合的五折结果和两种写入程序在共同输入目标下的误差。两张表使用 [v1.4.0](https://github.com/yz1qaq/RWP-MSA/releases/tag/v1.4.0) 已有测量，原六幅图和九张表的数值均保留。

**v1.4.0** 增加[列共享实验与复现流程](sharing/README.zh-CN.md)。48 个已评估的程序覆盖两种选列流程、两种图像参照和十个中间惩罚。另有按重复组划分的五折重拟合、前一层编辑及计算精度对照。旧版本保留在 [v1.3.0](https://github.com/yz1qaq/RWP-MSA/releases/tag/v1.3.0)。

基础流程包含[原生列编辑](native/code/fit.py)、[全部列子集的下界](native/code/bound.py)、[完整 BF16 前向](native/code/forward.py)、[固定文字换图](native/code/exchange.py)、[文本解码器生成](native/code/qprobe.py)和[时序分类对照](native/code/temporal.py)，并保留[解析校准、布局、转移与门控实验](followup/README.md)。受控规则使用监督拟合和额外的音视频输入投影。单独训练的比较方法使用梯度。

[重复训练对比](native/results.md#repeatability)记录了时序对照的波动。即使离线汇总核验通过，重新训练后的逐字段严格核验仍可能报告差异。

## 用普通电脑核对主要数字

使用标准 Python 3.10 或以上版本，保留断言。下载仓库后，以下检查可离线完成，无需数据集、模型、API 或其他 Python 包。要保存报告，请指定一个尚不存在的仓库外目录。去掉 `--out` 即可只读检查。

```bash
git clone --branch v1.5.0 https://github.com/yz1qaq/RWP-MSA.git
cd RWP-MSA
python3 -B paper.py --out ../rwp-report
python3 -B native/article.py --out ../rwp-article
python3 -B native/figure_data.py --out ../rwp-plots
python3 -B native/audit.py --out ../rwp-native-report
python3 -B sharing/audit.py
python3 -B sharing/tables.py --out ../rwp-rows
python3 -B -m unittest discover -s tests
```

[正文表格导出](native/article.py)按展示精度生成11 张表的 12 份 CSV。表 II 的两个分表分别导出。[来源说明](native/results.md)区分了重算结果和既有记录。

[图文实验数据](native/figure_data.py)导出图 5 与补充图 S1 的 32 个点估计及区间。[图 4 的 48 个实测点](sharing/data/paths.csv)可用[绘图脚本](sharing/figure.py)单独生成。图 6 复用早期版本的 `rwp-report/figures/figure8.tsv`，保留旧文件名。

[受控实验核验](paper.py)从汇总记录重算编码器比较。[新增实验核验](native/audit.py)检查新结果并导出 `native.csv`，含实验条件、恢复误差、区间和下界。[单元示例](examples/pairs.py)使用合成输入。

### 如何读结果

| Qwen3-VL，4,088 条，Q1，交替 OMP | 拟合误差 | 整列复制的较大恢复误差 | 系数重建的较大恢复误差 |
|---|---:|---:|---:|
| 灰图，分列 | 53.22% | 2.49% | — |
| 灰图，联合 | 52.55% | 19.18% | 2.45% |
| 无图，分列 | 71.93% | 3.21% | — |
| 无图，联合 | 70.93% | 20.24% | 3.20% |

单轴写入在固定归一化除数和精确算术下可按设计恢复。实测问题是这种限制对拟合输入干预的代价。灰图参照下，交替选列时的差距为 0.66 个百分点，改用同时选列和对应的分配规则后为 3.67 个百分点。差值由未舍入误差计算。低恢复误差本身不能证明编辑复现了图像变化，也不能确定原模型中的视觉机制。

同一参照下两种方案使用相同的 64 列。拟合误差以输入干预为尺度，恢复误差以实际写入的变化为尺度。末列允许保留系数并重建权重，只在联合拟合中运行。


| 标准划分 | 分类样本 | 可做响应检验 | 专用布局 VP 误差 | 混合布局 VP 误差中位数 |
|---|---:|---:|---:|---:|
| CH-SIMS v2 | 1,034 | 1,022 | 1.05% | 50.01% |
| CMU-MOSEI | 4,659 | 4,569 | 1.68% | 50.05% |
| MELD | 2,608 | 2,595 | 1.05% | 50.06% |
| CREMA-D | 2,453 | 2,453 | 0.80% | 50.13% |

**撤去视觉极性（VP）。** 每次检验取目标响应、其他三项视听响应和两项文本分数中最大的相对误差，越低越好。混合布局取十种布局的中位数。撤销前，每种混合布局在 10,754 条样本上的类别都与专用布局一致。对四个目标分别撤销时，专用单元恢复与理想删项在 43,016 次决策中有 103 次不同。若能直接访问独立的加性系数，可以直接减去对应项。

**视频互斥五折。** 在 CH-SIMS v2 上，经过解析校准的程序相对其纯文本状态，宏平均 F1 和准确率分别提高 2.96 和 3.32 个百分点。478 条文本与视觉评分冲突的样本中，视觉效应有 476 条与拟合项同向，358 条与人工视觉评分同向。两项指标分别衡量规则忠实度与人工一致性。

## 在服务器上从输入复跑

1. 在计算服务器按[输入清单](docs/inputs.md)取得有权使用的数据和模型，准备[编码器、解码器环境](docs/experiments.md#environments)。输入、缓存和实验目录均放在仓库外。
2. 先运行 `python3 -B reproduce.py full --plan` 和 `bash followup/replay_all.sh --plan` 查看计划。按[完整顺序](followup/README.md#model-replay)完成基础实验，之后运行解析校准、布局、配对、转移、槽位和匹配对照。[早期图文与示例分析](docs/experiments.md#earlier-supplementary-analyses)可单独运行。
3. Qwen3-VL 可按[原生图文说明](native/README.zh-CN.md)独立运行。其他新增对照复用第 2 步的结果。各次复跑使用独立目录。对 `native/audit.py` 指定 `--native-run` 或 `--controlled-run` 可逐字段核对。

## 区分历史结果

本版图表对应关系见[结果索引](native/results.md)。[v1.2.0 的实验说明](followup/README.md)与 `figure6.csv`、`figure8.tsv` 保留旧编号。[v1.1.0](https://github.com/yz1qaq/RWP-MSA/tree/v1.1.0) 的视频互斥增益 2.80 和 3.29 使用有限差分的纯文本结果。改用解析校准后有一条接近并列的文本预测改变。`abstract` 同样是历史实验配置的名称。

仓库不含第三方数据、转录、媒体、模型权重、拟合补丁、逐样本输出或论文源稿。推理不调用大模型服务。原创代码和说明公开可查，暂不额外授予使用许可。第三方材料遵循各自条款。
