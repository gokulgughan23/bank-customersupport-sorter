# Banking Support Intent Classification

Can a small open model, fine-tuned on a cheap GPU, sort banking customer messages as well as much bigger models?

In this project I classify customer support messages into **77 intents** (things like `card_arrival`, `pin_blocked`, `transfer_timing`) using the [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) dataset. I built it one notebook at a time so I could learn the full workflow of a real ML project: preparing data, setting a baseline, fine-tuning, auditing the data and comparing models honestly.

Everything runs on a single **NVIDIA T4 GPU** on Google Colab Pro.

---

## Results so far

All scores are on the same **validation set of 500 messages**. I'm keeping the official test set (3,080 messages) locked away until the final evaluation.

| Notebook | Model | Training data | Val accuracy | Notes |
|---|---|---|---|---|
| 02 | Qwen2.5-1.5B-Instruct, prompted only | none | **35.8%** | about 9% of answers were made-up labels |
| 03 | Qwen2.5-1.5B-Instruct + LoRA fine-tune | original train | **88.4%** | 28.6 min on a T4, 1 epoch |
| 05 | Qwen2.5-1.5B-Instruct + LoRA fine-tune | cleaned train | **88.4%** | same settings, only the data changed |
| 04 | Sentence embeddings + logistic regression | original train | **92.6%** | trains in seconds on a CPU |
| 04 | Sentence embeddings + logistic regression | cleaned train | **93.0%** | after fixing 61 label errors |

For reference, the best published results on Banking77 are around 93–94% (on the official test set).

### What I found

1. **Fine-tuning made a huge difference.** The same 1.5B model went from 35.8% to 88.4% after one epoch of LoRA training, and I only trained 1.18% of its parameters.
2. **The simplest model won.** Logistic regression on sentence embeddings beat my fine-tuned LLM by 4.2 points, and it trains in seconds without a GPU. I didn't expect that, and it changed how I think about picking models.
3. **Banking77 has real label errors.** Using cleanlab plus a manual review, I found and fixed 61 mislabeled training examples and dropped 24 that were too ambiguous to label.
4. **Fixing them didn't help either model.** Logistic regression went up 0.4 points (within noise), and Qwen didn't change at all (88.4% → 88.4%). So wrong training labels weren't the main problem. Most remaining mistakes come from intents that mean almost the same thing, like `card_arrival` vs. `card_delivery_estimate` or `top_up_failed` vs. `pending_top_up`.
5. **Logistic regression's lead is real, not luck.** On the 41 val messages where the two models disagree, logistic regression is right 32 times and Qwen 9 times.
6. **The two models make different mistakes.** If I could always pick whichever one is right, accuracy would be 94.8%, higher than either model alone.
7. **The validation set has label errors too.** In 19 of the 26 messages both models get "wrong," they give the same answer, and it often looks more correct than the label. So both models are probably a bit better than their scores show.

---

## How I built it

### Notebook 01: Preparing the data
[`notebooks/01_prepare_data.ipynb`](notebooks/01_prepare_data.ipynb)

- Downloaded Banking77 (train and test CSVs, columns `text` and `category`).
- **Checked for leakage:** found and removed 6 training messages that also appeared in the test set (after lowercasing and trimming spaces). I didn't touch the test set itself.
- Split off a **500-message validation set** from train (`random_state=42`).
- Final splits: **train 9,497 / val 500 / test 3,080**, 77 intents.
- Looked at class balance: the biggest intent has 177 examples, the smallest has 34.

### Notebook 02: Baseline with prompting only
[`notebooks/02_before_finetune.ipynb`](notebooks/02_before_finetune.ipynb)

- Loaded `Qwen2.5-1.5B-Instruct` in 4-bit with Unsloth.
- Wrote a system prompt that lists all 77 intents and asks for JSON only: `{"intent": "<intent>"}`.
- Wrote reusable `predict()` (batched generation) and `evaluate()` functions. The evaluator checks valid JSON rate, real-label rate, accuracy and speed, and prints the mistakes so I can read them.
- **Result: 35.8%.** The JSON was always valid, but about 9% of answers were labels that don't exist, and the model mixed up intents with similar meanings a lot.

### Notebook 03: LoRA fine-tuning
[`notebooks/03_finetune.ipynb`](notebooks/03_finetune.ipynb)

- Used **LoRA** (r=16, alpha=16) on all attention and MLP layers. That's 18.5M trainable parameters out of 1.56B (1.18%), which is why it fits on a T4.
- Formatted the training examples exactly like the prompt (system, user, assistant JSON), so the model learns the same task it will be asked to do.
- Used `train_on_responses_only` so the model is only graded on its JSON answer, not on repeating the long system prompt.
- Sequence packing combined 9,497 examples into 2,376 training rows to save GPU time.
- 1 epoch, effective batch size 16, learning rate 2e-4, 8-bit AdamW, fp16. **Took 28.6 minutes on a T4.** Training loss dropped from 0.30 to about 0.04.
- **Result: 88.4%**, with 99.8% real labels.
- **Error analysis:** about half of the 58 mistakes were in four groups of near-duplicate intents (transfer status, top-ups, exchange rate vs. cash withdrawal, card arrival vs. delivery estimate). The weak intents weren't the rare ones; they were the ones that overlap in meaning.
- The trained LoRA adapter (68 MB) is saved privately on the Hugging Face Hub.

### Notebook 04: Auditing the data
[`notebooks/04_data_audit.ipynb`](notebooks/04_data_audit.ipynb)

Here I kept the model fixed and only changed the **data**, to see whether better labels would help.

1. **Sentence embeddings:** `all-mpnet-base-v2` turns each message into 768 numbers that capture its meaning.
2. **5-fold cross-validation:** a logistic regression predicts each training message using a model that **never saw that message**. This is important, because a model that trained on a wrong label just learns it and repeats it back.
3. **cleanlab** compares those predictions to the given labels and flagged **112 suspicious rows** (1.2% of train).
4. **Manual review:** I exported the flagged rows to Google Sheets and decided for each one: fix, drop (too ambiguous) or keep (the label was actually right). I reviewed the first rows myself, used an AI assistant (Claude) to draft decisions for the rest, then checked them. **61 fixed, 24 dropped, 27 kept.** Every decision is in [`data/audit/label_review.csv`](data/audit/label_review.csv).
5. **Retrained on the cleaned data** ([`data/processed/train_clean.csv`](data/processed/train_clean.csv)): val accuracy went from 92.6% to 93.0%.

This lines up with earlier research on label noise in this dataset ([Ying & Thomas, 2022, *Label Errors in BANKING77*](https://aclanthology.org/2022.insights-1.19)).

### Notebook 05: Qwen on the cleaned data
[`notebooks/05_qwen_clean_data.ipynb`](notebooks/05_qwen_clean_data.ipynb)

Logistic regression beat Qwen, so here I tried to find out why.

1. **Retrained Qwen on the cleaned data** with exactly the Notebook 03 settings: same model, LoRA, prompt, learning rate, seed and 1 epoch. The only change was the training data. I deliberately didn't train 3 epochs and just look at epoch 1, because the learning rate schedule depends on the total number of epochs, so that would have been a hidden second change. Training took 32.8 minutes.
2. **Result: 88.4%, exactly the same as before.** The only difference was that it never made up a label (100% real labels vs. 99.8%).
3. **Compared both models message by message** on the same 500 val messages (both trained on the cleaned data):

| | Count |
|---|---|
| Both right | 433 |
| Only Qwen right | 9 |
| Only logistic regression right | 32 |
| Neither right | 26 |

- **Logistic regression's wins** are mostly inside the overlapping intent groups: transfer status, top-ups, exchange rate (card vs. cash withdrawal) and card arrival vs. delivery estimate.
- **Some "wins" on both sides are on questionable labels**, so part of logistic regression's edge may come from matching how this dataset's annotators tended to label similar wordings.
- **Val has the same label errors I fixed in train.** For example, *"my card was frozen due to putting in the wrong pin too much"* is labeled `declined_cash_withdrawal` in val, where both models say `pin_blocked`. I'd fixed that exact mistake in the training data.

---

## What I learned

**About data**
- **Check for leakage first.** Duplicate messages between train and test would have made every score look better than it really was.
- **Benchmarks aren't perfect.** Even a well-known dataset had dozens of clearly wrong labels.
- **A model being confident doesn't mean it's right.** cleanlab flagged "Why did my payment get declined?" at 95% confidence, but that message honestly fits two intents. A person still has to read the flagged rows and decide.
- **Out-of-fold predictions:** to judge whether a label is wrong, you need a prediction from a model that never trained on it. Cross-validation gives you that for every row, and with a cheap model it only takes seconds.
- **Do the slow step once.** I computed the embeddings once and reused them for all 5 folds, so the whole audit took a few minutes.

**About models**
- **Prompting alone wasn't enough** for 77 fine-grained labels. Fine-tuning is what made it work.
- **LoRA** makes fine-tuning possible on a small GPU by training small add-on layers rather than the whole model.
- **Always compare against a simple baseline.** If I hadn't tried logistic regression, I would have assumed the LLM was the best option.
- **Change one thing at a time.** Keeping the model fixed and changing only the data let me say exactly what caused each change in accuracy.
- **Watch for hidden changes.** Training 3 epochs and looking at the epoch 1 checkpoint sounds like the same thing as a 1-epoch run, but it isn't: the learning rate schedule is different. A fair comparison has to match those details too.
- **The right model depends on the task.** For a fixed list of labels with lots of examples, a simple classifier was better and far cheaper. An LLM would earn its place when the task needs more than picking a label, like pulling out details, writing a reply or handling labels that change often.

**About running experiments honestly**
- **Keep the test set locked away** until the very end, and make every decision on the validation set.
- **Small differences can be noise.** With 500 examples, ±2 points can be luck, so +0.4 isn't a real improvement.
- **A negative result is still a result.** "Cleaning the labels didn't help much" told me where the real problem is: overlapping intents.
- **Compare on the disagreements.** Two overall scores can't tell you if a gap is real. Looking only at the messages where the models disagree (32 vs. 9) can.
- **Look at the actual mistakes.** Reading the messages both models got "wrong" showed that many were really label errors in the validation set.

**Mistakes I made (and fixed)**
- I reran one cell three times and silently deleted 1,500 rows. Now I always use **Restart and Run All**.
- I left a Colab GPU running for 4 hours by accident. Now I end the runtime ("Colab: Remove Server" in VS Code) whenever I step away.
- I wrote a notebook that loaded CSVs from GitHub before I had actually pushed them, and got a 404 error. Now I check the files are on GitHub before running.

---

## Repository structure

```
bank-customersupport-sorter/
├── data/
│   ├── processed/
│   │   ├── train.csv          # 9,497 rows (after leakage removal and val split)
│   │   ├── val.csv            # 500 rows
│   │   ├── test.csv           # 3,080 rows, official test set, untouched
│   │   └── train_clean.csv    # 9,473 rows after the label audit
│   └── audit/
│       └── label_review.csv   # all 112 flagged rows with review decisions
├── notebooks/
│   ├── 01_prepare_data.ipynb
│   ├── 02_before_finetune.ipynb
│   ├── 03_finetune.ipynb
│   ├── 04_data_audit.ipynb
│   └── 05_qwen_clean_data.ipynb
└── README.md
```

## How to run it

1. Open a notebook in Google Colab, or in VS Code with the [Colab extension](https://marketplace.visualstudio.com/items?itemName=Google.colab), and connect to a **T4 GPU** runtime.
2. Run the notebooks in order. Each one loads its data straight from this repo, so the only setup is the `pip install` in the first cell.
3. Notebooks 03 and 05 need a Hugging Face token to upload the trained adapters.

**Tools I used:** Python, pandas, scikit-learn, Unsloth, Hugging Face Transformers/TRL, PEFT (LoRA), sentence-transformers, cleanlab.

