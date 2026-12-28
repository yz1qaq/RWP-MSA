# 复现原生图文模型的权重编程与可解释性实验

[English](README.md) · [项目首页](../README.zh-CN.md) · [原有受控实验](../followup/README.md)

受控实验先在冻结特征上拟合情感规则，语音和视觉需要新增输入投影。原生图文实验直接使用 Qwen3-VL 的图文接口，只改写末层前馈网络的输出矩阵。目标取自同一个模型改变输入前后的分数差。选列和拟合均不使用人工情感标签。两条路线都不对预训练模型做反向传播。单独训练的分类器用于性能对照。

[原始提示词](protocol/prompts.json)收录两种图文问法、图像描述指令和五种中文后缀。[拼接说明](../docs/prompts.md)指出换行、末尾空格和标签编码的差别。离线测试将这些字符串与推理程序的常量逐字比较。无需调用写作助手。

正文图 4、表 VII、表 IX 和最后四张补充表见[列共享复现流程](../sharing/README.zh-CN.md)。可先执行 `python3 -B sharing/audit.py` 检查汇总。需要模型推理时，先完成下方原生模型流程，保留缓存后再运行扩展脚本。

## 一、离线核对数字

在仓库根目录使用 Python 3.10 或更高版本，保留断言。以下命令无需 GPU、模型或数据集。

```bash
python3 -B paper.py
python3 -B native/audit.py --out ../native-check
python3 -B native/replay.py native --plan
python3 -B native/replay.py controlled --plan
```

第一条核验原有受控实验，第二条从[原生实验](reference/native.json)、[新增对照](reference/controlled.json)及[重复训练与配对比较](reference/replication.json)的汇总记录重算混淆矩阵指标、五折与种子统计，检查误差公式和恢复记录。新目录内的 `native.csv` 含 22 行，其中 8 行是两个问题、两种参照和两种 64 列布局的主要比较，其余为列数与随机分配对照。省略 `--out` 时只读。后两条打印执行计划。汇总文件无法重新生成逐条预测和重采样区间。

安装 NumPy 和 SciPy 后还可运行 `python3 -B -m unittest discover -s native/code`。测试涵盖写入方向、分配、枚举小模型全部掩码验证下界，以及固定文本换图的已知解。另用 `python3 -B native/interpolation.py` 在 25 个合成问题上穷举七列的 2,187 种取值，每列依次允许保留零、一半或全部改动。数学下界允许连续插值，要求所有输入共用同一组比例。按输入选掩码或改变更新方向均不在此范围内。

## 二、独立运行原生图文实验

计算服务器上须准备以下两个输入，遵循各自的使用条款。文件大小和 SHA-256 见[清单](protocol/inputs.json)。其中 CH-SIMS v2 仅供下一节的受控实验使用。

| 本地位置 | 来源 |
|---|---|
| `$ASSETS/mvsam/MVSA-multiple.zip` | [MVSA-Multiple 原压缩包](https://huggingface.co/datasets/yiming-l21/MVSA-M/tree/b7b0cd7fbf3dbfbd165bdf3517e41e5778ea77a0) |
| `$VL_MODEL`，内含四个权重分片、词表、模板、处理器与配置 | [Qwen3-VL-8B-Instruct 固定版本](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) |

14 个模型文件约占 16.34 GiB，数据压缩包另占 0.88 GiB。旧命令 `inputs.py mvsa --fetch-models` 只提供早期编码器。请保留原始数据压缩包。

实验使用 Linux、CPython 3.10.22、PyTorch 2.6.0、CUDA 12.4、Transformers 4.57.1、BF16 和 SDPA。下列串行程序可在单张 24 GiB RTX 3090 上依次执行。预留模型、数据、环境和中间结果所需的空间。

```bash
P="$(cd .. && pwd -P)"
python3.10 -m venv "$P/rwp-vl"
export VL_PYTHON="$P/rwp-vl/bin/python"
"$VL_PYTHON" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
"$VL_PYTHON" -m pip install -r native/requirements-vl.txt
"$VL_PYTHON" -m pip check
export ASSETS="$P/assets"
export VL_MODEL="$ASSETS/Qwen3-VL-8B-Instruct"
export CUDA_VISIBLE_DEVICES=0
export VL_RUN="$P/rwp-native-01"

"$VL_PYTHON" -B native/replay.py native --work "$VL_RUN" --through index
```

以上命令核对 15 份输入的大小和 SHA-256，运行测试并建立划分。在第一次模型前向前，请查看 `logs/index-*.log`。保留上面的环境变量，在下方串行命令与后文三卡命令之间任选一种。审计输出请使用新目录。

```bash
"$VL_PYTHON" -B native/replay.py native --work "$VL_RUN" --resume
python3 -B native/audit.py --native-run "$VL_RUN" --out "$P/rwp-vl-replay-report"
```

19,600 条记录有 4 张图像解码失败。训练、验证和测试分别有 13,642、1,866 和 4,088 条，涉及 12,552、1,758 和 3,497 个重复组。以相同图像字节或规范化文本建立连通组，不能据此断言作者互不重叠。

为每次独立实验使用仓库外全新的绝对路径。`--through` 指定执行到哪一步，`--resume` 从该工作目录继续。脚本记录代码摘要、命令、日志和完成标记。恢复任务时保留相同的解释器、代码、输入和批次顺序。如果手工修改过中间产物，请另建目录。

有三张型号一致的显卡时，可在核对索引后用下面的命令替换串行的 `--resume` 命令。请按实际情况选三个互不重复的设备号。采集时按整批分配，之后按独立实验条件分配，批大小保持不变。每个工作目录只启动一个调度程序。串行程序会核对代码和执行计划，记录全部 17 步的完成状态。各卡进度见 `logs/parallel-*.log`。只有工作目录尚不存在时才去掉 `--resume`。

```bash
CUDA_VISIBLE_DEVICES=0,1,2 "$VL_PYTHON" -B native/parallel.py --work "$VL_RUN" --resume
```

原生模型复跑结束后，可用下面的 CPU 脚本独立复核换图结果。它会重读图像投票，用实际换图记录还原配对，核对一致次数、相对原模型的配对区间、分列与联合布局之差，并计算平局给半分时的探索性结果。精确复现重采样端点时，需要保持参与抽样的图像对顺序一致。

```bash
"$VL_PYTHON" -B native/photo_check.py --work "$VL_RUN" --archive "$ASSETS/mvsam/MVSA-multiple.zip"
```

### 独立复核响应误差

完成原生图文实验后，可用 [response_check.py](response_check.py) 在 CPU 上重算。此脚本仅依赖 NumPy，直接读取原模型、输入干预和四种权重状态下的类别分数。正类减负类得到极性，中性分数的两倍减去其余两类得到中性对比。每个方向分别归一化，常数因子相消。

```bash
OPENBLAS_NUM_THREADS=1 "$VL_PYTHON" -B native/response_check.py --work "$VL_RUN"
```

程序核对 22 种配置和 5,632 个完整回滚批次的摘要。对 3,497 个组进行 5,000 次配对重采样。每种配置和四组配对差值各核对六个指标的点估计和区间，共 156 项。输出给出联合写入减去分列写入的差值，单位为百分点。拟合误差以输入干预为尺度，选择性恢复误差以各自写入的实际变化为尺度。两种恢复目标中的较大误差在每次重采样内计算。

## 三、复跑其余对照

先按[原有复跑流程](../followup/README.md#model-replay)完成基础模型和后续校准，保留 `ASSETS`、`BASE_RUN`、`OUT`、`ENCODER_PYTHON`、`DECODER_PYTHON` 的绝对路径。`OUT` 下应有 `matrix/setup.sh` 和 `matrix/runs`。单独重建 CREMA-D 时设置 `CREMA_RUN`。编码器和纯文本 Qwen3-8B 分别使用 Transformers 4.49.0 和 4.51.3。原生视觉语言模型另用上节的环境。

```bash
P="$(cd .. && pwd -P)"
export CUDA_VISIBLE_DEVICES=0
export CONTROL_RUN="$P/rwp-more-controls-01"
"$ENCODER_PYTHON" -B native/replay.py controlled --work "$CONTROL_RUN"
python3 -B native/audit.py --controlled-run "$CONTROL_RUN" --out "$P/rwp-control-report"
```

该流程先对齐有限差分和解析校准的逐条输出，检查限定方向空间的解，并重建未对齐序列。随后重跑四个编码器数据集的对照、引言验证集示例、文本解码器提示和自由生成实验，最后训练时序对照并按整段视频重采样。输入、模型和评分均在计算服务器本地处理。

### 复核五折 LoRA 对照

[五折训练函数](../experiments/controls/lora_folds5.py)只接收训练部分的数据，保存第 5 轮参数后才评估留出折。标准划分另外用开发集宏平均 F1 选轮。请保留基础运行目录和解析校准输出。以下命令用计算服务器上的 NumPy 核对。

```bash
"$ENCODER_PYTHON" -B native/fold_check.py --base-run "$BASE_RUN" \
  --matrix "$OUT/matrix/runs/matrix" > "$P/lora-check.json"
```

[核验脚本](fold_check.py)检查 CH-SIMS v2 和 MELD 的 60 次训练，包括样本和来源划分、各轮步数、权重与输出文件摘要、标签以及同解析校准程序的样本对应关系。每个种子先合并五折混淆矩阵。对应记录位于 `reference/replication.json → lora_folds`。离线审计重算每个种子的分数和均值，再与逐种子及汇总 CSV 对照。`off` 在同一模型中关闭辅助分数，`refit` 单独训练纯文本模型。表 S27 使用后者。

### 单独复跑时序对照

[时序复跑脚本](sequence_repeat.py)直接复用三份序列输入文件和既定划分。请保留原有运行目录。每次用新的 Python 进程，只暴露一张显卡。输出目录应位于仓库、原运行目录和校准目录之外，每次使用新路径。训练结束后再比较。

```bash
export CUDA_VISIBLE_DEVICES=0
"$ENCODER_PYTHON" -B native/sequence_repeat.py train \
  --source "$CONTROL_RUN" --out "$P/repeat"
"$ENCODER_PYTHON" -B native/sequence_repeat.py compare \
  "$CONTROL_RUN" "$P/repeat" > "$P/compare.json"
```

`compare` 先核对样本顺序、分组和标签，再检查 logit。它按输入和划分给出字节相同的数组数、预测变化数、平均分及多模态时序对照相对权重程序的差值。在比较命令末尾加 `--strict` 时，任何 logit 字节差异都会使退出状态非零。如需快速检查，给两次训练和比较命令都加上 `--probe`。此时只使用三个模态一起输入的模型、种子 17 和首个视频互斥折，不能代替完整实验。

主结果保留首次运行。第二次从相同输入和种子出发，纯文本对照的 18 份 logit 数组逐字节一致。多模态时序对照在标准划分的 3,102 次预测中有 216 次变化，在视频互斥的 13,209 次预测中有 114 次变化。每个种子各计一次。按视频隔离时，跨种子的宏平均 F1 和准确率均值从 62.60% 和 75.98% 变为 62.74% 和 76.04%。权重程序为 57.05% 和 78.42%。标准划分中，宏平均 F1 差值区间的下端点改变了符号。参见[第二次训练记录](reference/replication.json)和[结果解释](results.md#repeatability)。

严格核验以第一份记录为参照，所以相同硬件上的再次训练也可能返回非零状态。请查看 `report.json` 中的完整 `differences` 列表。`trained_control_differences` 统计其中涉及多模态时序训练的字段数量。核验脚本保留全部差异，其余字段的变化需要单独排查。

### 检查确定性设置

这一附加诊断只改变时序分类对照的训练设置，论文保留初次运行的结果。准备一份已完成的受控实验和两个新目录。两次均只使用同一张显卡。`--deterministic` 在导入 PyTorch 前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，再启用确定性算法。两次均关闭 TF32 和 cuDNN 的自动性能搜索。若当前环境缺少某个算子的确定性实现，程序可能报错。

```bash
(
set -eu
export CUDA_VISIBLE_DEVICES=0
for tag in a b
do
  "$ENCODER_PYTHON" -B native/sequence_repeat.py train \
    --source "$CONTROL_RUN" --out "$P/fixed-$tag" --deterministic
done
"$ENCODER_PYTHON" -B native/fit_check.py --source "$CONTROL_RUN" \
  "$P/fixed-a" "$P/fixed-b" > "$P/fit-check.json"
"$ENCODER_PYTHON" -B native/sequence_repeat.py compare \
  "$P/fixed-a" "$P/fixed-b" --strict
)
```

[fit_check.py](fit_check.py) 需要 NumPy、PyTorch 和两份训练输出。仅加载自己生成的可信检查点。它在 CPU 上核验训练设置和样本对应关系，用逐条预测重算每次拟合的混淆矩阵与分数，再核对检查点张量和训练记录。重定向的报告也请指定新文件名。`compare --strict` 严格比较预测分数数组的字节。若只检查第一折，使用两个新目录，给两次训练、检查和比较命令都加 `--probe`。另用两个新目录，将两次训练命令中的 `--deterministic` 去掉，即可检查默认设置的结果。每组请另存一份报告。

同一张 RTX 3090 上，第一折种子 17 的 881 次预测中，两次默认训练相差 8 次，两次确定性训练相差 0 次。完整的两次确定性训练覆盖两种划分、三个种子和两种输入，36 对预测分数数组中有 36 对逐字节一致，36 对检查点中有 36 对全部张量一致。每个种子重复计入，合计 32,622 次预测中有 0 次不同。此结果限于本次环境，不能据此确定首次差异来自哪一个算子，也无法保证跨设备或跨版本相同。数据见[三组比较](reference/replication.json)的 `stability` 字段。

## 四、结果口径

- 文件名中 `joint` 表示原提问 Q1，`rewrite-joint` 表示只改写提问的 Q2。`gray` 是均匀灰图，`noimage` 是移除图像块。同一参照内，`distinct64`、`joint64`、`random64` 用相同的 64 列，分别为分列、联合和打乱分配后重新拟合。两种参照分别选列。
- 主要结果使用 `effect_direct_*`。`fit` 以输入干预引起的实际分数变化为尺度。`rp` 和 `rn` 衡量撤销极性和中性时相对已写入变化的误差。`worst` 取二者的较大值。`hybrid_0` 和 `hybrid_1` 要求保留轴达到真实参照分数。
- `effect_suffix_*` 是 BF16 末层重放诊断。`bound_*` 使用记录的状态、实际权重差和实数域末层公式。下界覆盖整列复制和沿原有更新方向的连续插值。每列的插值比例须在所有样本间共享。下界不涵盖 BF16 实际运算，也不涵盖改变更新方向的操作。保留拟合系数后可重建新列值。另一项[投影实验](code/recover.py)仅用原始列、编辑列和已知的读出方向来重建。两者都允许写入新的列值。汇总分别见 `permissions_*` 与 `projection`。
- [图像描述检验](code/captions.py)选取 128 个组各一幅图像，记录首词元变化和仅后续变化的数量。`captions` 中的 `mean_tv` 为首步词表分布的平均总变差，取值在 0 与 1 之间。受控实验的 `qgeneration` 则使用文本解码器和中文前缀。两者都不评价生成质量。
- 3,534 条代理标签依赖两种模态的投票。64 条投票冲突样本没有融合标签。方向分析先对原始正负标签分数作差，再判符号。精确零值计为不一致。换图诊断固定文字，每组按原始次序取第一条，双向互换的两条一起重采样。合成图文没有人工标签。[图像顺序对照](code/ordered.py)只比较两幅原图各自得到的投票顺序。结果字段 `image_order` 按[预先记录的条件](protocol/image-order.md)区分极性、正负相反子集和中性。

[实验与脚本对应关系](README.md#reading-the-output)列出每个问题的入口。另见[初始方案](protocol/plan.md)、[预先固定的比较](protocol/design.md)、[后续追加检验](protocol/amendments.md)和[读出投影对照](protocol/operation.md)。这些是对既有划分的探索性扩展。

## 五、核验差异与保留原始记录

可同时指定 `--native-run` 和 `--controlled-run`。核验脚本逐项比较选定实验的全部公开字段。计数、类别须相同，连续量的绝对容差为 1e-8。存在差异时返回非零状态，指定 `--out` 可在 `report.json` 中查看。结构异常会直接报错。硬件、软件和批次形状都可能影响 BF16 舍入、验证选择与训练结果，请保留第一份差异报告。

工作目录含原始文本、索引、激活、预测、选中示例、拟合结果和列备份，应保存在计算服务器。公开仓库仅含代码、提示模板、实验方案和汇总数据，暂不额外授予使用许可。
