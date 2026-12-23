# 面向多模态情感分析的预训练语言模型可逆权重编程

[English](README.md) · [方法与指标](docs/method.md) · [提示词](docs/prompts.md) · [数据与模型](docs/inputs.md) · [运行指南](docs/experiments.md) · [表格与证据](docs/results.md)

**两个模型对每条输入的预测都一样，恢复两个前馈单元后，它们还能同样准确地撤销视觉对情感极性的影响吗？** 这组实验通过改变权重的写入位置来回答这个问题。

我们用带标签的训练样本在冻结特征上拟合规则，通过前向探测和线性方程求解计算待写入的参数。语音、视觉分别对极性和中性判断产生影响。每一项贡献都可以写进预训练前馈层中独立的一对单元。写入前保存相应的行、偏置和列，便能单独恢复其中一对，也能回滚全部改动。

权重编程需要监督信息和校准样本，计算过程不需要反向传播。作为对照的 LoRA、全量微调和学习式融合模型单独训练。

## 先用普通电脑检查

以下命令只需要 Python 3.10 标准库。克隆后可以离线执行，无需下载模型或数据集。

```bash
git clone https://github.com/yz1qaq/RWP-MSA.git
cd RWP-MSA
python3 -B examples/pairs.py
python3 -B verify.py --tables ../rwp-tables
python3 -B -m unittest discover -s tests
```

第一个例子用合成数字演示如何恢复单元对。第二个命令检查文件摘要，从**公开汇总结果**复算指标，并导出中英文正文表 II 至 XI、投稿候选补充材料表 S2 至 S28，以及完整版中的 51 个表号。两版有重叠。候选版表 S1 涉及逐样本案例，可以在[计算服务器上单独重建](docs/experiments.md#earlier-supplementary-analyses)，案例未上传。导出目录须为新路径。只检查、不导出时，运行 `python3 -B verify.py` 即可。

## 从输入重新运行实验

在计算服务器上按[输入说明](docs/inputs.md)获取有权使用的数据和模型，并按[环境说明](docs/experiments.md)安装依赖。把输入、结果和仓库放在同级的不同目录。先从 CH-SIMS v2 的三分类开始。

```bash
python3 -B reproduce.py sims2 --plan
python3 -B inputs.py sims2 --list
python3 -B inputs.py sims2 --assets ../assets --verify
python3 -B reproduce.py sims2 --assets ../assets --work ../rwp-run
python3 -B verify.py --work ../rwp-run --scope sims2
python3 -B inspect_pair.py --work ../rwp-run --dataset sims2 --row 0 --pair VP
```

最后一条命令在真实模型上写入完整程序，随后恢复视觉极性单元对。它比较两次前向计算的类别分数，回滚后核验原始模型参数。输出中不包含原始话语。

使用 `python3 -B inputs.py abstract --list` 查看另外两套数据和检查文件。准备好后，继续在同一目录运行以下命令，补齐 MELD、CREMA-D 和按来源视频划分的五折实验。

```bash
python3 -B reproduce.py abstract --assets ../assets --work ../rwp-run
python3 -B verify.py --work ../rwp-run --scope abstract
```

[完整运行步骤](docs/experiments.md#full-registered-run)覆盖梯度基线和解码器回滚。`full` 检查 326 张结果表。`measurements` 单独核对其余 21 张表中的固定字段，并检查耗时和显存记录是否合理。不同机器的实测开销可以不同。

拟合程序和选取参数时都不会读取 `reference/`。本地程序无需调用大模型服务。[运行指南](docs/experiments.md)还列出二分类、三分类、混合布局、穷举恢复、梯度基线、Qwen3-8B 和非任务文本回滚实验的入口。

复核早期的写入位置、混合布局和人工标注对照时，先运行 `disjoint` 或 `full`，再使用 `score_support.py`。图文对照单独使用 `mvsa`，只有这一项需要 MVSA-Multiple 原始压缩包。具体表号和入口见[补充材料对照表](docs/results.md#selected-supplement)。

核对时可加 `--report ../strict.json`，保留具体差异及对应的表名、行号和字段。默认使用严格检查。少量浮点诊断值可能因设备或计算顺序变化，详见[差异核对](docs/experiments.md#inspect-differences)。分类计数必须一致。

## 关键结果

| 三分类评测 | 已校准的文本程序 F1 / 准确率 | 加入语音和视觉 | 提升百分点 |
|---|---:|---:|---:|
| CH-SIMS v2 标准划分 | 52.73 / 73.89 | 57.86 / 78.43 | +5.13 / +4.55 |
| CH-SIMS v2 视频不重叠 | 54.26 / 75.13 | 57.05 / 78.42 | +2.80 / +3.29 |
| MELD 标准划分 | 64.35 / 68.29 | 65.94 / 69.33 | +1.58 / +1.04 |
| CREMA-D 演员不重叠的代理任务 | 23.67 / 55.03 | 74.95 / 77.66 | +51.29 / +22.63 |

F1 指宏平均 F1。两项指标均以百分数表示，增益用舍入前的数值计算。CH-SIMS v2 标准划分中，142 个测试视频有 127 个也出现在训练集。CREMA-D 使用固定台词和表演情绪，增益需要结合任务性质解读。

- **布局能否支持局部撤销**　按视频划分时，十种混合布局与专用布局在恢复前的类别预测一致。只允许恢复两个单元时，专用布局撤销视觉极性的联合响应误差为 1.14%，混合布局的中位数为 50.02%。
- **撤销后预测是否一致**　三套数据上，恢复单元对与理想减项在 24,380 次判断中有 67 次给出不同类别。每条样本对应四次干预。
- **分数变化能否解释**　CH-SIMS v2 中，文本与视觉标注极性相反的 123 条测试片段里，视觉极性项使 101 条的分数向视觉标注方向移动。该比例衡量分数变化的方向。

外部加法规则可以精确删除一项，构建成本也更低。本工作研究把规则写入模型以后，哪些布局仍然支持局部撤销。具体定义与适用范围见[方法说明](docs/method.md)。

## 公开范围

[实验代码](experiments)包含拟合、写入、干预与评测流程。[协议目录](protocol)记录输入版本、校验值、提示词、标签词、词元编号和表号。[汇总结果](reference)可用[核对程序](checks)和[测试](tests)检查。

仓库不包含第三方原始数据、音视频、模型权重、权重补丁、逐样本预测及论文源稿。可直接复算的范围见[表格索引](docs/results.md)。本次公开代码和复现说明，暂不授予额外许可。第三方数据、模型及软件沿用各自的使用条款。
