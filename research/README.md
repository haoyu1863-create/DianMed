# 典医译研究权重

本次发布对应验证实验的第三种训练顺序（20261217），两组均从 [Tencent Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B/tree/9a341cd1b679d3efd23b46e847b01745a71ed792) 出发，做了 3,280 次全参数监督微调更新。下表是这两个检查点的验证分数，计分使用 300 条语段和 32 条独立术语。

| 代号 | 语段损失占比 | 语段 chrF++ | 术语 chrF++ | 语段触顶 |
| --- | ---: | ---: | ---: | ---: |
| w50 | 50% | 49.75 | 53.30 | 6 |
| w100 | 100% | 52.42 | 22.67 | 4 |

w50 兼顾独立术语和语段翻译。w100 保留相同批次位置，将独立术语的损失权重设为零。另有重复语段填满全部位置的 budget 实验，仅归档了实验记录和预测，未保留可分发的权重。三个训练顺序的分数见 [full_scores.csv](full_scores.csv)。自动分数衡量译文与参考文本的重合程度，译文可能误译、漏译或重复，使用时请核对原文。

## 下载与校验

下载本仓库源码并进入根目录。使用 Python 3.9 或更高版本执行以下任一命令。每份检查点含 27 个分卷，下载与拼接共需约 8 GB 空间。脚本会验证每个分卷和完整文件的 SHA-256，失败后可重用已下载的完整分卷。

```sh
python research/download.py w50
python research/download.py w100
```

可通过 `--cache` 和 `--output` 指定缓存和模型目录。若已从 [研究版发布页](https://github.com/haoyu1863-create/DianMed/releases/tag/research-v0.2.0) 下载对应型号的全部分卷和 `DianMed-config.zip`，将它们放在同一文件夹并使用 `--offline --cache 文件夹路径`。模型目录包含 BF16 safetensors、分词器、对话模板、配置及许可。核验值见 [weights.json](weights.json)。

这些检查点供研究使用，采用 [Apache 2.0](../licenses/Tencent-Hy-MT2.txt)。Windows 与安卓客户端使用 [稳定版 GGUF](https://github.com/haoyu1863-create/DianMed/releases/tag/v0.1.1)，无法直接导入这些 safetensors。客户端预览包沿用原有推理模型。训练语料、出版译文及逐条预测未随仓库发布。


# DianMed | From Terminology to Context
Statistical supplement, 23 December 2026. All results are automatic comparisons to edition translations or lexical forms. The 22 new groups used validation material only. The 100-passage test comes from the original locked comparison. No independent human ratings are included.

## Reproduce the new paired intervals without text or model weights
Extract the archive. Use Python with NumPy and sacrebleu==2.6.0. Run python verify_intervals.py from the extracted directory. It checks 44 full-schedule or work-omission contrasts and 72 prompt contrasts, including sensitivity analyses. The gzip files store paired numerical sufficient statistics for each anonymized corpus group, in common order across sides A and B for each contrast. Each contrast uses its own population. The verifier resamples whole groups 3,000 times with seed 20261207 and reproduces both scores, A minus B, and its 2.5th and 97.5th percentiles. This checks the arithmetic after aggregation. Re-extraction and the original test analysis require the private project data.

## Reading the tables
* group_receipts.csv lists 21 sets of 332 validation outputs and a separate 3,900-generation protocol. Counts include repeat runs and term tasks. Blank backup digests indicate no separate local full-weight backup in this round. protocols/ contains settings, checksums and aggregate scores, with no training texts.
* full_scores.csv contains 3 orders by 5 objectives. w0, w10, w50 and w100 give the percentage of passage loss. budget fills every position with a passage. Average across orders within each objective for Table 4. In-text match is a percentage of 644 pairs. full_intervals.csv gives paired contrasts by order (Table 5) and work omission (Table 6). Clean comparisons drop outputs capped or flagged on either side. work_holdout.csv additionally requires a stable base output for its clean rows.
* prompts.csv and prompt_intervals.csv cover Table 7 and A3. A is no prefix. original, strict and flexible denote reference, required and context-sensitive glossary prompts. Suffix _placebo denotes equal-token unrelated text. The match metric is a percentage, its difference is in percentage points. The 606 prompted pairs come from 225 passages. Clean rows use a common unflagged subset across the seven conditions within each model. Capping and repetition can overlap.
* prior_panels/score_by_work.csv covers Tables 3 and A2. All, Other and Macro4 denote the pooled test, the test excluding Ben Cao Gang Mu, and the unweighted mean of four work scores. paired_validation.csv contains the three early-order contrasts and legacy batched glossary runs. Use the single-passage contrasts for primary glossary inference. repetition_sensitivity.csv covers the original 400-step experiment.
* Source is supplied for inspection. In a private project copy with the original relative layout, run python source/analysis/calc_ter.py, then python source/analysis/paired_final.py full, python source/analysis/paired_final.py single and python source/analysis/aggregate.py from the project root. These require the retained aligned records, frozen glossary spans and predictions. The analysis writes beside the scripts. Copy the resulting CSV and gzip files beside verify_intervals.py for replay. The source/training directory contains the relevant runner code, not a standalone training distribution. The remote layout places the helper modules from fullft_cloud/incoming under training/incoming. Base weights, licensed texts, training manifests, model outputs and device-specific runtime files are excluded. Software snapshots are identified by the SHA-256 manifest.
