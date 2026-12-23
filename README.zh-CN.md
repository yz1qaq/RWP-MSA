# 面向多模态情感分析的预训练语言模型可逆权重编程

[English](README.md) · [论文复现指南](followup/README.md) · [数据与权重清单](docs/inputs.md) · [运行环境](docs/experiments.md) · [提示词](docs/prompts.md) · [方法](docs/method.md)

**两个模型对每条样本都给出相同类别，恢复两个前馈单元时，能否同样干净地撤去视觉极性？** 本研究把同一条拟合规则写入预训练语言模型。专用布局把一个模态的一项情感对比交给一对单元。混合布局则让不同模态共用这些位置。恢复时写回备份的输入行、偏置与输出列，同时撤去所选单元的附加输入。

**v1.2.0** 公开了[解析校准及布局实验](followup/addon)、[单元配对](followup/pairs)、[极性转移、槽位及对照实验](followup/transfer)、[解码器门控](followup/addon/code/q8eval.py)、实验方案和汇总结果。编程过程在冻结特征上进行监督拟合，无需对编码器反向传播。音频和视觉还需要输入投影。微调、LoRA 和学习式融合对照使用梯度。

## 用普通电脑核对主要数字

使用标准 Python 3.10 或以上版本，保留断言。下载仓库后，以下检查可离线完成，无需数据集、模型、API 或其他 Python 包。要保存报告，请指定一个尚不存在的仓库外目录。去掉 `--out` 即可只读检查。

```bash
git clone --branch v1.2.0 https://github.com/yz1qaq/RWP-MSA.git
cd RWP-MSA
python3 -B paper.py --out ../rwp-report
python3 -B -m unittest discover -s tests
```

[paper.py](paper.py) 校验两组实验的文件摘要，逐项检查响应轴并从各折记录重算主要数字。输出含 `headline.json`、`followup.json`、`figures/figure6.csv` 和 `figures/figure8.tsv`。[单元示例](examples/pairs.py) 使用合成输入。若要重建逐条预测和重采样所用的数据，请按[模型复跑步骤](followup/README.md#model-replay)操作。

### 如何读结果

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
3. 对照报告核对当前结果和归档表。运行 `python3 -B paper.py --replay "$OUT" --out ../local-report` 可从完成的复跑目录重算摘要和图 6、图 8 的数据。分别检查硬件测量、低精度推理和统计量。为每轮复跑保留独立目录，已有结果不覆盖。

## 区分历史结果

[复现指南](followup/README.md)给出本稿的表号和文件对应关系。[v1.1.0](https://github.com/yz1qaq/RWP-MSA/tree/v1.1.0) 仍可取用。`verify.py --tables` 和[原表索引](docs/results.md)沿用早期编号。旧版五折增益 2.80、3.29 对应有限差分校准，其纯文本得分与解析校准不同。`abstract` 也是早期实验配置的名称。复核本稿摘要请用 `paper.py`。

仓库不含第三方数据、转录、媒体、模型权重、拟合补丁、逐样本输出或论文源稿。推理不调用大模型服务。原创代码和说明公开可查，暂不额外授予使用许可。第三方材料遵循各自条款。
