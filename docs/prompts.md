# Runtime strings and design instructions

[Overview](../README.md) · [Method](method.md) · [Protocol](../protocol)

**Follow-up templates.** The [template code](../followup/addon/code/templates8.py) contains the additional prompt conditions. See [the experimental plan](../followup/addon/design.md) for their roles. Task suffixes are distinct from research instructions.

## Image–text and decoder prompts in v1.3.0 through v1.5.0

[Runtime prompts](../native/protocol/prompts.json) preserves the two English question prefixes, the image description instruction and the five Chinese suffixes. The strings are extracted from the released programs. They contain no example text or images. Access to an authoring assistant is unnecessary for evaluation.

- [Qwen3-VL sentiment](../native/code/native.py) uses the model's chat template. The user content starts with an image when present. Append the post directly after the final space in the chosen prefix. The newline before `Post: ` is literal. Gray keeps the image slot and uses RGB (128, 128, 128). No image omits the slot. The text is unchanged. In particular, the rewritten question still mentions the image. Q2 reuses the edit fitted with Q1.
- [Text processing](../native/code/data.py) removes nulls and collapses whitespace. The separate duplicate key uses normalized text for grouping. Preserve the actual post for model input. [Exchanges](../native/code/exchange.py) change the photo while keeping the same post text and question.
- [Image descriptions](../native/code/captions.py) use no post text. A fixed seed selects one subset of 128 images from group representatives. Greedy decoding allows up to 16 new tokens. This check measures changes in output.
- [Qwen3-8B](../native/code/qprobe.py) keeps the original prefix tokens. The suffix is tokenized separately, without special tokens. Punctuation and label order distinguish several prompts. The two decoders have different readout strings. Qwen3-VL reads `negative`, `neutral`, `positive` with IDs 42224, 59568 and 30487 and no leading spaces.

## What reaches the model

The [sentiment strings](../protocol/prompts_sentiment.json) and the [plain-text protocol](../protocol/prompts_plain_text.json) are the machine-readable records. Leading spaces, the initial newline of the English decoder suffix and the Chinese full stop matter. The masked encoders use one mask. The causal model reads the next-token logits at the suffix boundary with no sampling. Plain text uses no suffix or chat template.

| Checkpoint | Labels in negative, neutral, positive order | Vocabulary IDs |
|---|---|---|
| English BERT | `bad`, `average`, `good` | 2919, 2779, 2204 |
| Chinese WWM | `差`, `中`, `好` | 2345, 704, 1962 |
| Qwen3-8B, Chinese | `差`, `中`, `好` | 99572, 15946, 52801 |
| Qwen3-8B, English | `" negative"`, `" neutral"`, `" positive"` | 8225, 20628, 6785 |

[Masked readout](../experiments/text/netw.py) · [Suffix intervention](../experiments/controls/prompts5.py) · [Chinese next-token inputs](../experiments/controls/qwen_cache5.py) · [English next-token inputs](../experiments/controls/qwen_english5.py)

When a response denominator is zero, its relative error is undefined. Preserve the missing value when comparing a fixed edit under a changed prompt. Refitting under that new prompt answers a different question.

## Reconstructing the experiment design

The three briefs below are a condensed description for a new experimenter. They are distinct from the literal strings supplied to the classifiers. They do not identify an authoring assistant, reproduce a private conversation or specify a stochastic generation process. The numerical implementation and input manifest are the reproducible record.

1. **Program the readout.** Use training labels and frozen features to fit a text rule and two centered auxiliary terms. Use only forward evaluations and linear solves for the weight program. Keep the fitted external rule. Save the original rows, biases and columns before installation. Record scores for both paths on the same held-out inputs.
2. **Test localization.** Separate audio and visual contributions to polarity and neutrality. Calibrate the dedicated and mixed layouts on the same examples. Record prediction agreement before the intervention. Under a fixed whole-unit budget, measure the residual target response, changes in the protected responses and disagreement with ideal deletion. Retain failures as well as successes.
3. **Check interpretation and rollback.** Keep the source groups disjoint when fitting and evaluating each fold. Compare score shifts with independent modality ratings and use within-group reassignments. Compare the restored checkpoint with the original. Measure unrelated text separately with the edit left active.

## Earlier wording controls

The following table preserves the early masked suffixes, including their spaces, in quoted string form. P0 is the primary wording. P1 and P2 are included in the compact calibration code. Later suffix changes include a separate Chinese grade prompt in the runtime record. The remaining historical wordings and multi-task variants are provided for comparison. They are not extra steps in `reproduce.py full`.

| Index | English | Chinese | Historical use |
|---|---|---|---|
| P0 | `" Overall, it was [MASK]."` | `"。总的来说，我觉得很[MASK]。"` | main, head calibration, template mix |
| P1 | `" In my opinion, this was [MASK]."` | `"。我的评价是[MASK]。"` | head calibration, template mix |
| P2 | `" The review was [MASK]."` | `"。我给的是[MASK]评。"` | head calibration, template mix |
| P3 | `" My verdict was [MASK]."` | `"。这总体上算是[MASK]的。"` | template mix |
| P4 | `" It was a [MASK] experience."` | `"。给我的感觉很[MASK]。"` | template mix |
| P5 | `" I would describe it as [MASK]."` | `"。总评为[MASK]。"` | template mix |
| P6 | `" The impression it left was [MASK]."` | `"。我认为总体表现很[MASK]。"` | development wording |
| P7 | `" My assessment: [MASK]."` | `"。我的打分是[MASK]。"` | development wording |
| P8 | `" To me, it seemed [MASK]."` | `"。整体印象偏[MASK]。"` | development wording |
| P9 | `" In a word, [MASK]."` | `"。用一个字概括就是[MASK]。"` | test wording |
| P10 | `" I thought it was [MASK]."` | `"。说实话，我觉得挺[MASK]。"` | test wording |
| P11 | `" I would say the quality was [MASK]."` | `"。总体评价偏[MASK]。"` | test wording |
| P12 | `" My overall rating is [MASK]."` | `"。我会打一个[MASK]评。"` | test wording |

The next table records the three phrasings in each earlier task condition. The numeric suffix gives the number of classes. Some strings also occur in the preceding table.

| Language | Task | Original | Nearby wording | More distant wording |
|---|---|---|---|---|
| en | review2 | `" Overall, it was [MASK]."` | `" On the whole, it was [MASK]."` | `" Overall this film seemed [MASK]."` |
| en | review3 | `" I give this film a [MASK] rating."` | `" I give this movie a [MASK] rating."` | `" My three-way verdict on the movie is [MASK]."` |
| en | speech2 | `" The speaker said something [MASK]."` | `" The speaker says something [MASK]."` | `" Judging by the transcript, this is [MASK]."` |
| en | speech3 | `" The tone of the statement was [MASK]."` | `" The tone of this statement was [MASK]."` | `" From the words alone, I would call the sentiment [MASK]."` |
| en | video2 | `" What I see and hear is [MASK]."` | `" What I saw and heard was [MASK]."` | `" Based on voice and face, it sounds [MASK]."` |
| en | video3 | `" This video deserves a [MASK] review."` | `" The video deserves a [MASK] review."` | `" Taking the full clip into account, I would rate it as [MASK]."` |
| zh | review2 | `"。只看文字，我觉得很[MASK]。"` | `"。单看文字，我觉得很[MASK]。"` | `"。只按这句话判断，情绪偏[MASK]。"` |
| zh | review3 | `"。从字面看，我会给一个[MASK]评。"` | `"。从字面看，我会给它一个[MASK]评。"` | `"。给这句文字的三档评分是[MASK]。"` |
| zh | speech2 | `"。据此推测，实际感受是[MASK]的。"` | `"。由此推测，真实感受是[MASK]的。"` | `"。我猜他其实觉得[MASK]。"` |
| zh | speech3 | `"。说话人的总体态度为[MASK]。"` | `"。说话者的整体态度为[MASK]。"` | `"。根据台词，整段的情绪应该是[MASK]。"` |
| zh | video2 | `"。结合声音和表情，感觉挺[MASK]。"` | `"。结合声音与表情，感觉挺[MASK]。"` | `"。看神情听语气后，我认为很[MASK]。"` |
| zh | video3 | `"。我对这段视频的综合评价是[MASK]。"` | `"。我对这段短片的综合评价是[MASK]。"` | `"。从视听内容来看，这段的感受总体偏[MASK]。"` |
