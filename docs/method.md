# What is written, restored and measured

[Overview](../README.md) · [Run guide](experiments.md) · [Evidence map](results.md)

**Base implementation.** This page explains the original score construction and controls. The [current experiments](../followup/README.md) use [analytic calibration](../followup/addon/code/calibration8.py) and track two text scores in addition to the four audiovisual responses.

## 1. Define a score before touching the network

For a three-class task, the score vector is ordered **negative, neutral, positive**. Let $t$, $a$ and $v$ be the class scores fitted from frozen text, audio and visual features respectively. Ridge regression uses training labels encoded as one-hot vectors. The audio and visual outputs are centered on the training distribution. The main external score is $s=t+0.5a+0.5v$. There is no gradient update to the encoders. The external rule can remove either auxiliary term exactly and is a useful low-cost control.

The masked encoders read label-word logits at a single mask. [Runtime prompts](../protocol/prompts_sentiment.json) preserve spacing, labels and the token IDs used by the decoder. Binary tasks omit the middle word. The [plain-text probe](../protocol/prompts_plain_text.json) has no sentiment suffix. No language model is asked to generate a checkpoint at run time.

The [component fit](../experiments/encoder/program_edit.py) obtains the old logit contrasts, the desired change and a prompt detector. Up to 512 training states are used to probe the frozen readout. An auxiliary feature vector is supplied to the selected rows at inference time. The audio and visual evidence must come from a separate feature extractor or a documented feature file.

## 2. Write the program

Adding the same scalar to all class logits leaves the predicted label unchanged. Two directions therefore suffice for the three-class score. In label order, the polarity direction is $(-1,0,1)/\sqrt{2}$ and the neutrality direction is $(-1,2,-1)/\sqrt{6}$. The first favors positive over negative. The second favors neutral over the two polar classes.

The [encoder code](../experiments/encoder/addresses.py) ranks final feed-forward units by root mean squared activation times output-column norm on calibration inputs. Low-impact units are selected. For each unit, the original incoming row, bias and outgoing column are backed up. The program changes the selected rows and columns and adds input weights for the frozen auxiliary features. The output vocabulary head stays fixed.

The [paired write](../experiments/text/native.py) uses two opposite signs. For a scalar contrast request $d$ and the fitted detector output $g$, the signed response before the shared output direction is

$$
2\left[\operatorname{GELU}(8g+d/4)-\operatorname{GELU}(8g-d/4)\right].
$$

Near $g=1$ and for moderate $d$, both inputs are in the approximately linear part of GELU. Near $g=-1$, both activations are small. The detector is fitted on task and counterexample inputs. This is an approximate mechanism. The transformer layers, normalization and decoder still affect the logits. [Calibration](../experiments/matched/matched3.py) uses finite forward probes of the actual readout and a regularized linear solve. The original signed-pair identity alone cannot guarantee the resulting scores.

| Layout | What a pair represents | Intervention |
|---|---|---|
| Compact | One shared contrast, four units in total | A coefficient-aware edit can remove the desired auxiliary weights and their centering bias. A restricted restoration can only copy whole units. |
| Dedicated | One modality and one contrast, twelve units in total | Four text units and four each for speech and vision. Restore both members of the indicated pair and clear their auxiliary inputs. |
| Mixed | Parts of the centered audio and visual terms, twelve units in total | A random feature partition spreads evidence across the physical pairs. The total requested score stays fixed. Search over the same allowed whole-unit actions. |

Each mixed layout has its own calibration using the same sample and probe budget. The [partition code](../experiments/encoder/forward_columns.py) centers each part, so the two parts add back to the original term. Agreement of class predictions before withdrawal is checked independently of the score discrepancy. It does not imply bitwise equality of the internal states.

## 3. Withdraw one contribution

| Code | Target | Ordered positions in the twelve-unit patch, zero based |
|---|---|---|
| AP | Audio polarity | 4, 5 |
| AN | Audio neutrality | 6, 7 |
| VP | Visual polarity | 8, 9 |
| VN | Visual neutrality | 10, 11 |

Positions 0 through 3 encode text. Patch positions map to model-specific unit indices. After a `sims2` run, execute the command below to print those indices, compare centered score vectors and verify the original parameter digest at the end.

```bash
python3 -B inspect_pair.py --work ../rwp-run --dataset sims2 --pair VP --row 0
```

The row number indexes the filtered local test split. This inspection runs real forward passes. It does not update the model on disk. [The synthetic example](../examples/pairs.py) isolates the simpler algebra with a zero host contribution and one contrast. It is independent of the measured error below.

## 4. Distinguish four different outcomes

**Classification.** Accuracy is the fraction of correct labels. Macro-F1 is the simple mean of class F1 scores. The primary gain compares the calibrated multimodal program with the corresponding calibrated text program. It includes the benefit of additional inputs. It does not isolate a benefit of internal storage over an external rule.

**Response fidelity.** For each eligible example, one stream is reassigned at a time under the grouping constraints. The change in the two logit contrasts yields four response channels. For channel $j$, let $r_j$ be its response before restoration and $r'_j$ its response after restoring the target $b$. The desired response $r^*_j$ is zero when $j=b$ and $r_j$ otherwise. Using root mean square (RMS) over eligible examples and the twelve probe reassignments, the [joint error](../experiments/matched/stats3.py) is

$$
E_b=100\max_j\frac{\operatorname{RMS}(r'_j-r^*_j)}{\operatorname{RMS}(r_j)}.
$$

The worst of the four target errors is $E_{\max}$. A low residual in the targeted direction is insufficient when any protected channel also changes. The shared denominator convention, eligible set and target must match before two estimates are compared.

**Decision fidelity.** Let $z$ be the installed program's full score in common units. Let $s_{-b}$ be the external score with the target term removed. The [ideal comparison](../experiments/withdrawal/lib4.py) is the label from $z-(s-s_{-b})$. Compare it with the actual label after restoring the pair. Directly using the label of $s_{-b}$ would also count discrepancies that were present before the intervention. The 24,380 decisions comprise four targets for each of 6,095 examples. They are not independent draws.

**Human ratings.** The [sign check](../experiments/matched/human3.py) compares the polarity projection of the full score minus the restored score with a separate modality-specific annotation. In the CH-SIMS v2 conflict subset the text and the modality have opposite nonzero signs. The sign of a shift is different from the final class and does not establish human causal intent. Reassignment tests use 499 constrained permutations. [The replay](../experiments/controls/ratings_replay5.py) reconstructs their counts.

## 5. Separate rollback from retention

A **partial restoration** tests whether one term can be withdrawn while preserving the others. **Full rollback** copies all overwritten parameters back. **Off-task retention** measures what changes on unrelated text while the program is still installed. Exact restoration of stored weights makes no promise about behavior with those edits left active.

The causal decoder experiments use a different gated feed-forward block. The suffix and next-token label IDs, the numerical precision of the last block and the number of installed units are part of the condition. See [Qwen programming](../experiments/controls/qwen_program5.py), [centering](../experiments/controls/qwen_centering5.py) and [plain-text evaluation](../experiments/decoder/offtask6.py).

## Research context

This implementation builds on the paired-unit construction in [Li et al., WeightCode](https://arxiv.org/abs/2611.25476) and the prompt-dependent writing approach of [Skianis and Likas](https://arxiv.org/abs/2611.26841). The experiments here focus on how an arrangement of modality-specific contrasts affects selective restoration. The mixed layouts, equal intervention budgets and separate response, decision and annotation checks address this question directly.
