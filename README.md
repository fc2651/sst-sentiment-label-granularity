# SST sentiment label granularity

The only experiment entry point is [`sst5_bert_pilot.ipynb`](sst5_bert_pilot.ipynb). Despite the historical filename, it contains the full five-seed SST-5 comparison, validation-based checkpoint selection, one-time held-out test evaluation, RQ2 error analysis, teacher-feedback examples, and figure generation. The final report is [`507_final.pdf`](507_final.pdf).

## Dataset and experiment

- **Dataset:** [`SetFit/sst5`](https://huggingface.co/datasets/SetFit/sst5), loaded with Hugging Face Datasets. Each example has `text`, integer `label` (0–4), and `label_text`. The notebook audits all three official splits before training.
- **Models:** `bert-base-uncased` via Hugging Face Transformers; one five-class classifier and one matched three-class classifier per seed.
- **Coarsening:** very negative/negative → negative; neutral → neutral; positive/very positive → positive.
- **Seeds:** 42, 7, 17, 123, 2024. The full training split is used; validation macro F1 selects the best of up to three epochs (earliest epoch wins ties). Test is used only after selection, once per trained model.
- **Fixed settings:** batch size 16, maximum length 128, learning rate `2e-5`; BF16 autocast is used when supported.
- **Comparison:** direct three-class predictions are compared with the five-class model's probabilities aggregated by summing the two negative and two positive class probabilities.

The source audit found no empty/non-string text, invalid class IDs, or mismatched label text. It found 10 duplicate rows in train and one in validation; exact text overlaps across splits include `hey arnold !` (train/validation), `no. .` (train/test), and `what 's next ?` (train/test). These rows are retained rather than silently removed. The train/test overlaps are a limitation that could make test performance slightly optimistic.

## Running the notebook

Use a Python environment containing the dependencies listed below. From the repository root, launch Jupyter:

```text
python -m jupyter lab sst5_bert_pilot.ipynb
```

In Jupyter, choose the kernel for that environment, then select **Restart Kernel and Run All**. The first run may download `SetFit/sst5` and `bert-base-uncased` into the normal Hugging Face caches; network access is required if they are not cached.

The current notebook reuses the already completed seed-42 result and prediction files when both exist and pass the configuration checks. It then trains and tests seeds 7, 17, 123, and 2024, avoiding redundant seed-42 compute. If those seed-42 files are absent, it trains and tests all five seeds. The five observed matched training pairs took 957.5 seconds total (187.1 to 194.9 seconds per seed pair); peak GPU memory was 2.26 GiB allocated / 2.49 GiB reserved. A full fresh run therefore takes about 16 minutes on the RTX 4080 Laptop GPU used for this experiment. Seed-level results are seeded but not promised to be bit-identical across different hardware, CUDA/PyTorch versions, or nondeterministic kernels.

The experiment environment used Python 3.12.7, PyTorch 2.6.0+cu124, Transformers 5.23.0, Datasets 5.2.0, NumPy 2.5.5, scikit-learn, pandas, and Matplotlib 3.11.2. The notebook needs Jupyter/IPython, `torch`, `transformers`, `datasets`, `numpy`, `scikit-learn`, `pandas`, and a NumPy-compatible Matplotlib build. The plotting cells use Matplotlib `pyplot` and export 300-dpi PNGs plus vector PDFs.

## Outputs

All paths below are relative to the repository root:

| Output | Contents |
|---|---|
| `outputs/sst5_main_experiment/experiment_results.json` and `test_predictions.csv` | Seed-42 baseline results and predictions reused by the notebook. |
| `outputs/sst5_main_experiment/multiseed_results.json` | Dataset audit, per-seed validation histories, selected epochs, per-seed test metrics/classification reports/confusion matrices, cross-seed means and sample SDs, resource measurements, teacher examples, and RQ2 counts/proportions. |
| `outputs/sst5_main_experiment/multiseed_test_predictions.csv` | 2,210 test predictions per seed (11,050 rows total), including five-class labels, true/coarse labels, direct and probability-aggregated three-class predictions, and aggregated probabilities. |
| `outputs/sst5_main_experiment/rq2_error_categories.csv` | Per-seed and pooled counts, error shares, and total-test shares for the three mutually exclusive RQ2 error categories; correct predictions are listed separately. |
| `outputs/sst5_main_experiment/teacher_feedback_examples.csv` | Five real seed-42 held-out examples covering both adjacent-strength directions, both neutral-related directions, and a negative-to-positive reversal; includes original comments, true/predicted five-class labels, and both coarse predictions. Cross-split duplicate texts are excluded from these selected examples. |
| `outputs/sst5_main_experiment/figures/sst5_label_distribution.png` | Grouped vertical bars compare the five label counts across train/validation/test on a shared sample-count axis; legend entries show split sizes. |
| `outputs/sst5_main_experiment/figures/five_seed_test_metrics.png` | Upper bars group accuracy/F1 by metric and compare all three outputs (mean ± sample SD, zero baseline); different label spaces are not directly rankable. Two lower panels separately show three-class ordinal MAE and five-class custom cost mean ± sample SD; the cost includes intensity penalties and is not directly comparable with MAE. |
| `outputs/sst5_main_experiment/figures/pooled_confusion_matrices.png` | Row-normalized confusion matrices pooled across the five held-out runs, with counts in each cell. |
| `outputs/sst5_main_experiment/figures/rq2_error_categories.png` | Proposal-aligned neutral-related, adjacent same-polarity strength, and polarity-reversal error groups; bars show mean per-seed error share with sample-SD error bars, plus pooled counts and test shares. |

PNG figures are saved at 300 dpi. Running the plotting cells also generates vector PDF exports and a `figures/README.json` manifest; those generated files are not included in this repository.

To regenerate the analysis and figures without retraining, run the RQ2
analysis cell, the ordinal-distance and custom-cost cell, and all four
plotting cells in order. These cells read the existing saved predictions and
metrics. The three-class MAE uses negative/neutral/positive as 0/1/2. The
five-class cost uses 0 for correct, 0.5 for adjacent same-polarity strength
errors, 1 for neutral-related errors, and 2 for polarity reversals. These
weights are assumptions; because the five-class cost includes intensity
errors, it must not be ranked directly against three-class MAE.

### RQ2 category definitions

Each incorrect five-class test prediction belongs to exactly one RQ2 category:

1. **Neutral-related:** either the true or predicted class is neutral.
2. **Adjacent same-polarity strength error:** an adjacent intensity level is predicted within the negative pair or positive pair; neither class is neutral.
3. **Polarity reversal:** a negative class is predicted as positive or vice versa; neither class is neutral.

Correct fine-label predictions are reported separately. For pooled results, the three error categories contain 2,389 neutral-related errors, 2,380 adjacent strength errors, and 422 polarity reversals, summing exactly to 5,191 errors. Neutral-related errors include 1,296 true-neutral examples predicted non-neutral and 1,093 non-neutral examples predicted neutral. Outputs report each category as both a share of all errors and a share of all 11,050 seed-example test predictions.

## Limitations and reproduction notes

The experiment uses one model family, fixed hyperparameters, five seeds, and the same official test examples for every seed; cross-seed SD reflects run variability, not independent test samples. The test split contains two exact-text overlaps with train, which are kept to preserve the published split. The qualitative examples are selected from actual seed-42 held-out predictions and are illustrative, not a substitute for aggregate metrics. No TF-IDF baseline, binary task, or hyperparameter search is included.

The earlier 1,024-example smoke pilot is not part of the five-seed main-experiment statistics. Model weights are not saved. Results and figures are generated by the notebook's final analysis cells after test metrics and predictions are exported.
