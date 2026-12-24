# Input guide

[English overview](../README.md) · [中文概览](../README.zh-CN.md) · [Run guide](experiments.md)

Run these commands on the **compute host**. Choose the profile first. The `inputs.py` profiles cover the original experiments. For the independent Qwen3-VL run, use the [native instructions](../native/README.md#native-model-run) and [15 required files](../native/protocol/inputs.json). Skip the CH-SIMS v2 entry in that manifest for this run. The tab-separated list gives each local filename, expected digest, upstream project, revision and path. A listing never downloads a file.

```bash
python3 -B inputs.py sims2 --list
python3 -B inputs.py abstract --list > ../abstract-inputs.tsv
python3 -B inputs.py full --list > ../full-inputs.tsv
```

Only obtain files you are authorized to use. Follow the source projects' access procedures and citation instructions. A fingerprint records the specific input used in the experiments. It confers no right to obtain or redistribute that input. The data archives, model checkpoints, derivatives and any access credentials stay on the compute host.

## Minimal example

The `sims2` profile needs ten files, about 4.90 GiB. With the checkout in `RWP-MSA/`, use the following sibling directory. The model filenames appear under `chinese-roberta-wwm-ext/` in the listing.

```text
assets/
  sims.pkl
  sims2/
    meta.csv
    unaligned.pkl
  chinese-roberta-wwm-ext/
    added_tokens.json
    config.json
    pytorch_model.bin
    special_tokens_map.json
    tokenizer.json
    tokenizer_config.json
    vocab.txt
```

The v1 file is required even for v2. It supplies the earlier identifiers, source groups and normalized transcripts for the overlap audit. The v2 inputs come from the **supervised** partition. Do not substitute the unlabeled partition or an aligned representation.

After arranging the three dataset files, either supply the model files yourself or explicitly request the pinned public model. The helper validates each new file before making it available. It refuses to overwrite a different file and needs no stored login.

```bash
python3 -B inputs.py sims2 --assets ../assets --fetch-models
python3 -B inputs.py sims2 --assets ../assets --verify
```

An existing file with a different digest must be investigated. In particular, converting line endings, reserializing JSON, extracting CSVs through a spreadsheet, replacing weights with a conversion or using another tokenizer revision can change the bytes. Retain any old version separately. Use another asset root for an exploratory run.

## Dataset checklist

| Family | Expected local layout | Provenance and split |
|---|---|---|
| Stanford Sentiment Treebank | `sst5/{train,dev,test}.jsonl` | [SetFit/sst5](https://huggingface.co/datasets/SetFit/sst5). Sentence-level SST-5 is collapsed to the two or three categories specified by [dataw.py](../experiments/text/dataw.py). |
| MOSI and CH-SIMS v1 | `mosi.pkl`, `sims.pkl` | The unaligned 50 and 39 variants, respectively. See [MMSA](https://github.com/thuiar/MMSA) and the [CMU Multimodal SDK](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK). The manifest records exact distribution filenames. |
| MOSEI | `mosei.pkl` | The unaligned 50 variant. Keep the original split and array serialization. The [reader](../experiments/mosei/prepare.py) uses memory mapping. |
| CH-SIMS v2 | `sims2/meta.csv` and `sims2/unaligned.pkl`, plus the v1 file | [CH-SIMS v2 project](https://github.com/thuiar/CH-SIMS-v2). The [alignment check](../experiments/encoder/sims2.py) matches video and clip keys before checking annotations and splits. |
| MELD | `meld/MELD.Raw.tar.gz` and `csv/{train,dev,test}_sent_emo.csv` | [MELD](https://github.com/declare-lab/MELD). Keep the media archive intact. Use the three-way sentiment labels. The [loader](../experiments/encoder/meld.py) matches clips, decodes media and retains errors for audit. |
| CREMA-D | `crema/CREMA-D.zip`, `catalog/git.json` and the five files in `git/` | Review the [CREMA-D project instructions](https://github.com/CheyneyComputerScience/CREMA-D) and obtain authorized access. The archive file order and directory labels do not define our split. See below. |
| MVSA-Multiple (image experiments) | `mvsam/MVSA-multiple.zip` | The [pinned archive](https://huggingface.co/datasets/yiming-l21/MVSA-M/tree/b7b0cd7fbf3dbfbd165bdf3517e41e5778ea77a0) is shared by the early `mvsa` experiment and the native Qwen3-VL profile. Leave it compressed. |
| Plain-text retention | `preserve_en.parquet` and `preserve_zh.parquet` | The validation shards of [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext) and [CLUE TNEWS](https://huggingface.co/datasets/clue/clue). Text columns are `text` and `sentence` respectively. |

Upstream packaging can change. The data repository names in the listing describe the versions whose bytes match this study. They do not replace the originating projects' access conditions. Use trusted original sources and verify digests before loading any serialized input, particularly pickle and PyTorch binary files.

### MOSEI fragments

A complete `mosei.pkl` with the pinned SHA-256 works on its own. For a split distribution, place the thirteen files `mosei_unaligned_50.pkl.part00` through `.part12` in `../assets/mosei/`. The optional join checks each digest in order, writes a temporary file, checks the combined 13,652,131,313 bytes and leaves the parts in place.

```bash
python3 -B inputs.py compact --assets ../assets --join-mosei
```

### Optional text and image control

The following profile is the earlier encoder control. For Qwen3-VL use the [native model manifest and workflow](../native/README.md#native-model-run). The original MVSA-Multiple archive is shared by both.

The [MVSA-Multiple reader](../experiments/encoder/mvsa.py) checks 19,600 label records before image decoding. It joins records with identical image bytes or matching normalized text of at least four characters. A connected component stays in one split. The two modalities receive separate majority votes. When both votes exist and have no opposite polarity, the sign of their sum defines the three-class proxy. Ties and conflicts provide no training target. Opposite votes are retained for the cue-direction test. The zero sentinel outside the proxy mask is never a neutral target.

Use `python3 -B inputs.py mvsa --list` to inspect the revision and filenames. BERT base uncased and DINOv2 small are shared with other profiles. Relative to `full`, the only additional input is the 945,326,976-byte ZIP file.

### CREMA-D provenance

The listing includes the original README, license, sentence map and two rating tables at one pinned upstream revision. Store the two tables directly under `git/`. To obtain just the public Git tree metadata, run the command below or save the response from the URL in the listing. This operation retrieves no clips or votes.

```bash
python3 -B inputs.py crema --assets ../assets --fetch-catalog
```

The [audit](../experiments/matched/crema.py) verifies archive members against the upstream tree. It derives script text and documented exclusions from the local manual. It removes repeated decoded features before reading ratings. It maps anger, disgust, fear and sadness to negative, happiness to positive and neutral to neutral. Cross-polarity ties for the target are excluded. Speaker identifiers determine the split by a fixed hash ordering, with 60 training actors and 31 held out. This is a proxy for studying audiovisual evidence under repeated scripts.

## Models and verification

| Local directory | Checkpoint |
|---|---|
| `chinese-roberta-wwm-ext` | [HFL Chinese RoBERTa WWM extended](https://huggingface.co/hfl/chinese-roberta-wwm-ext) |
| `bert-base-uncased` | [BERT base uncased](https://huggingface.co/google-bert/bert-base-uncased) |
| `wavlm` and `dino` | [WavLM base plus](https://huggingface.co/microsoft/wavlm-base-plus) and [DINOv2 small](https://huggingface.co/facebook/dinov2-small) |
| `distil` and `electra` | [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) and [ELECTRA small generator](https://huggingface.co/google/electra-small-generator) |
| `Qwen3-8B` | [Qwen3-8B at the study revision](https://huggingface.co/Qwen/Qwen3-8B/tree/2069b3fae1114555f3c020c81410e51fa0f656f2). The tokenizer configuration at this revision matters. |

For each `inputs.py` profile, `--fetch-models` requests only the models used by that profile. The `mvsa` command does not download Qwen3-VL. No dataset is fetched automatically. A file with a 64-digit digest uses SHA-256. A 40-digit value is an upstream Git blob identifier, including the Git object header. The CREMA-D tree is checked for the expected revision and completeness, then used for the member checks. See [core input digests](../protocol/core.json), [input revisions](../protocol/core_sources.json) and [workspace validation](../workspace.py).

| Profile | Digest-checked files | Approximate total input size |
|---|---:|---:|
| `mvsa` | 8 | 1.37 GiB |
| `sims2` or `illustrations` | 10 | 4.90 GiB |
| `compact` | 17 | 15.17 GiB |
| `abstract` | 30 | 17.84 GiB |
| `interpretability` | 41 | 18.14 GiB |
| `full` | 59 | 46.65 GiB |

The independent native profile uses 14 model files (16.34 GiB) and the original compressed MVSA-Multiple archive (0.88 GiB). If the archive is already present and passes the digest check, reuse it. The `full` total above covers the original experiments only.

Sizes exclude the tree metadata, optional unjoined fragments, Python environments and generated outputs. The `full` input count includes the joined MOSEI file once. Some historical manifests contain optional entries for earlier exploratory analyses. Only the groups printed for the requested profile are required.
