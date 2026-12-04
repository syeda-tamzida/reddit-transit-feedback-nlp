# Same Need, New Words?

### Distinguishing Semantic Novelty from Domain Shift in Transportation Feedback

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-fine--tuning-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-RoBERTa%20%7C%20Qwen2.5-FFD21E)
![scikit-learn](https://img.shields.io/badge/scikit--learn-baselines-F7931E?logo=scikitlearn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT%20(code)-green)

Course project for **CS554 Natural Language Processing** (Prof. Xiaozhong Liu), Worcester Polytechnic
Institute, Fall 2026. Team: **Syeda Tamzida Akter** and **Vincent Nyamollo**.

> [!IMPORTANT]
> **Research question.** When a rider comment does not fit our transit-request taxonomy, is it a
> **genuinely new need** (semantic novelty), or a **familiar need written in Reddit style** (domain shift)?

---

## Contents

[The idea](#the-idea) · [Key findings](#key-findings) · [Pipeline](#pipeline) · [Results](#results) ·
[Repository layout](#repository-layout) · [Quick start](#quick-start) · [Data](#data) ·
[Limitations and next steps](#limitations-and-next-steps)

---

## The idea

Transit agencies sort rider feedback into a fixed list of request types, learned from **formal public
comments**. Most riders, though, talk on **Reddit**, in a very different style. When a Reddit comment
does not fit the list, there are two possible reasons:

| | Comment | What it really is |
|---|---|---|
| **A** | “Please improve bus reliability.” | Formal comment: fits the taxonomy |
| **B** | “My bus never shows up on time.” | **Same need, new words:** domain shift |
| **C** | “i don’t know if it’s worth $6 over the $3 airbart, or the $1.95 city bus” | **Genuinely new need** (fares): semantic novelty |

Confusing B with C either buries real new needs or invents fake categories. This project builds and
tests a pipeline that tells them apart, and trains our own models so it runs without paying for an API.

## Key findings

| | Finding | Evidence |
|---|---|---|
| 1 | **Our own fine-tuned model matches GPT** at finding rider feedback | RoBERTa-base **0.82 F1** vs GPT filter 0.81, trained only on GPT labels |
| 2 | **Domain shift is real**, and the best in-domain models lose the most | RoBERTa-base **0.81 → 0.38** from Pittsburgh to Reddit; 112 Reddit examples lift it to **0.53** |
| 3 | **Novelty thresholds must be calibrated per platform** | False “new need” alarms drop from **up to 36% to 3–10%** |
| 4 | **Distance detectors need a semantic space** | Near chance in word space (0.46–0.51 AUROC), **0.67** in fine-tuned transformer space |
| 5 | **Fares and safety are the genuinely new needs** | 38 candidate groups → **6** after taxonomy-aware review; fares (53) and safety (28) lead |

---

## Pipeline

```mermaid
flowchart LR
    A[("Pushshift Reddit<br/>41,907 transit comments<br/>14 subreddits")] --> B["① Filter<br/>GPT relevance screen<br/>1,574 of 3,000 kept"]
    B --> C["② Extract<br/>status · category · subtype<br/>verbatim evidence · place"]
    C --> D["③ Distill<br/>TF-IDF · DistilRoBERTa<br/>RoBERTa-base · Qwen2.5 + LoRA"]
    C --> E["④ Detect novelty<br/>confidence vs distance<br/>per-platform threshold"]
    D --> E
    E --> F["⑤ Discover<br/>embed · cluster<br/>taxonomy-aware review"]
    P[("Pittsburgh public<br/>comments, 7,196<br/>(private)")] -.-> D
    H[["60 hand-coded<br/>test comments"]] -.-> B & C & D
```

<details>
<summary><b>Design choices</b></summary>

- **Evidence-grounded extraction.** Every extracted request must quote the comment. Quotes are checked
  against the text; unsupported items are flagged for review, not silently dropped (45 of 45 verified).
- **Three-way status.** IN_TAXONOMY / OUTSIDE_TAXONOMY / NOT_RELEVANT_FEEDBACK, so real concerns the
  taxonomy misses are kept for discovery instead of being forced into the nearest category.
- **Request–place pairs.** Each request carries its own place as written and a role (problem location,
  origin, destination, requested location, route, systemwide).
- **Distillation.** GPT is the teacher, used once to label; our models are the students that run for free.
- **Domain calibration.** A comment from platform *p* is flagged new only if its novelty score
  exceeds τ<sub>p</sub>, the 95th percentile of scores on known (in-taxonomy) comments from that same
  platform. Reddit needs only 54 known comments and no novel examples.
- **Versioned prompts** and **standard-library HTTP** for every OpenAI call.

</details>

---

## Results

All filtering and labeling scores use the **60 hand-coded evaluation comments**, which were never used
to tune prompts or train models.

### 1 · Finding the feedback

![Relevance filter F1 for keyword rule, our trained models and GPT](figures/results_relevance.png)

Every local model was trained only on **2,940 GPT filter labels**. Full RoBERTa-base matches the GPT
filter with no API cost.

### 2 · Reading the request

| Feedback detection | Category + subtype | Outside-taxonomy | Request + place | Evidence quotes |
|:---:|:---:|:---:|:---:|:---:|
| **0.87** F1 | **0.71** F1 | **0.70** F1 | **0.42** F1 | **45 / 45** verbatim |

GPT’s extraction agrees with our 3-way status on 48 of 60 comments. Places are the weak spot: Reddit
says “the 36”, “downtown” or “my stop”, not what a planner would write.

### 3 · Domain shift

![Category F1 on Pittsburgh and Reddit for four models](figures/results_domain_shift.png)

The models that fit the formal Pittsburgh comments best lose the most on Reddit; a small amount of
Reddit data recovers part of the gap. *(Reddit test labels here come from GPT, because only 18
hand-coded comments contain in-taxonomy requests.)*

### 4 · Novelty detection and calibration

![False alarm rate with Pittsburgh and Reddit-calibrated thresholds](figures/results_calibration.png)

<details>
<summary><b>All novelty detectors (AUROC and recall)</b></summary>

| Space | Detector | Hidden-category AUROC | Reddit novel AUROC | Recall (calibrated) |
|---|---|:---:|:---:|:---:|
| TF-IDF | Confidence threshold (MSP) | 0.68 | 0.64 | 0.12 |
| TF-IDF | Distance: category centroid | 0.54 | 0.46 | 0.05 |
| TF-IDF | Distance: 10 nearest | 0.62 | 0.51 | 0.08 |
| DistilRoBERTa | Confidence threshold (MSP) | 0.60 | 0.60 | 0.04 |
| DistilRoBERTa | Distance: category centroid | 0.54 | 0.58 | 0.14 |
| **DistilRoBERTa** | **Distance: 10 nearest** | **0.67** | 0.61 | 0.08 |
| RoBERTa-base | Confidence threshold (MSP) | – | 0.64 | 0.10 |
| RoBERTa-base | Distance: category centroid | – | 0.57 | 0.07 |
| **RoBERTa-base** | **Distance: 10 nearest** | – | **0.67** | 0.05 |
| Qwen2.5-0.5B + LoRA | Confidence threshold (MSP) | – | 0.54 | 0.05 |
| Qwen2.5-0.5B + LoRA | Distance: 10 nearest | – | 0.51 | 0.17 |
| GPT | Taxonomy-aware review (60 hand-coded) | – | – | 0.62 at 6% false alarms |

*Hidden-category test:* the smaller categories are split into three groups; each group is hidden
during training, and the detectors must flag its comments as new (mean over the three groups).

</details>

### 5 · What is genuinely new?

![From 38 candidate groups to 6 new-category candidates](figures/results_discovery.png)

The taxonomy-aware review sends 5 groups back to existing subtypes, rejects 5 as not transit concerns
(taxis, parking, roads) and 1 as too vague. About **20%** of concerns first labeled “outside” fit an
existing subtype when checked one by one: domain shift, not novelty.

<details>
<summary><b>Animation of the first 23-concern discovery test</b></summary>

![23 outside-taxonomy concerns grouped into 14 clusters and reviewed against the taxonomy](figures/category_discovery.gif)

Each group is proposed as a new category (green) or rejected as not a transit concern or too vague
(grey). [MP4](figures/category_discovery.mp4) · made with
`ONLY=discover python video/make_video.py . figures/category_discovery.mp4`.

</details>

---

## Repository layout

```text
reddit-transit-feedback-nlp/
├── list_months.py · get_reddit.py · combine.py · check_results.py   ① collect Reddit comments
├── filter_relevance.py · filter_feedback.py                        ② relevance filter, split by status
├── label_reddit.py · show_comments.py                              ③ evidence-grounded GPT labeling
├── score_reddit_eval.py                                            ④ GPT vs human coding
├── discover_categories.py                                          ⑤ category discovery
├── experiments/
│   ├── exp_all.py          TF-IDF baselines: relevance filter, domain shift
│   ├── human_a.py          every relevance filter vs the 60 hand-coded comments
│   ├── novelty.py          novelty detectors with and without calibration
│   └── prep_colab.py       training files for models/ (same splits)
├── models/
│   ├── train_roberta.py    fine-tune DistilRoBERTa
│   ├── train_llm.py        full RoBERTa-base and Qwen2.5-0.5B with LoRA
│   ├── heldout_test.py     hidden-category novelty test
│   └── RoBERTa_transit_finetune.ipynb   Colab (GPU) version
├── results/                results of the fine-tuned models
├── figures/                README charts (make_readme_figures.py) and discovery animation
├── reddit_data/ · *.csv · *.jsonl · *.xlsx                          data and labels (see Data)
└── video/make_video.py     animation script
```

---

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate                       # Windows (macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
huggingface-cli login                        # avoids download rate limits
```

| Step | Command | Notes |
|---|---|---|
| Collect | `python get_reddit.py` then `python combine.py` | → `reddit_transit_all.csv` |
| Filter | `python filter_relevance.py` | asks for your OpenAI key (hidden prompt) |
| Label | `python label_reddit.py` | needs the private `taxonomy_v2.py` |
| Evaluate | `python score_reddit_eval.py` | against `Reddit_Hand_Coding_60.xlsx` |
| Baselines | `python experiments/exp_all.py` · `python experiments/novelty.py` | need private Pittsburgh data |
| Train | `python experiments/prep_colab.py` then `python models/train_llm.py all` | about 5 h on a CPU |
| Discover | `python discover_categories.py` | a few cents of API use |

> [!NOTE]
> Scripts that call GPT read the key from `OPENAI_API_KEY` or ask for it with a hidden prompt; never
> hard-code a key. `taxonomy_v2.py` and the Pittsburgh comments (`pittsburgh_results.jsonl`) are
> private and not part of this repository.

> [!TIP]
> On Windows, if `pip.exe` is blocked use `python -m pip`; if the optional `kernels` package is
> blocked, run `python -m pip uninstall -y kernels` (the training scripts do not need it).

---

## Data

| | |
|---|---|
| **Source** | [`fddemarco/pushshift-reddit-comments`](https://huggingface.co/datasets/fddemarco/pushshift-reddit-comments) (monthly Parquet, Jan 2012 – Feb 2016) |
| **Subreddits** | r/pittsburgh, r/transit, r/seattle, r/chicago, r/boston, r/nyc, r/sanfrancisco, r/bayarea, r/washingtondc, r/philadelphia, r/portland, r/toronto, r/losangeles, r/urbanplanning |
| **Months** | 2015-03, 2015-06, 2015-09, 2015-12, 2016-01, 2016-02 (2016-02: r/pittsburgh and r/transit only) |
| **Format** | lowercase, punctuation split into tokens; usernames not kept |

<details>
<summary><b>Files included</b></summary>

| File | Contents |
|---|---|
| `reddit_data/reddit_transit_YYYY-MM.csv` | Keyword-matched comments per month |
| `reddit_transit_all.csv` | All months combined and cleaned (41,907 comments) |
| `Reddit_Transit_Exploration.xlsx` | Keyword-rule exploration: comment types and places by city |
| `pilot_300.csv` | Stratified pilot sample (294 comments, 21 per subreddit) |
| `reddit_labels.jsonl`, `_v2`, `_v3` | GPT labels for three prompt versions (v3: 460 comments) |
| `reddit_request_pairs*.csv` | The same labels, one row per request or concern |
| `relevance.jsonl`, `reddit_transit_concerns.csv` | Relevance filter on 3,000 comments and the 1,574 kept |
| `discovered_categories.csv`, `concern_assignments.csv` | Discovery on all 202 outside-taxonomy concerns (38 groups) |
| `Reddit_Hand_Coding_60.xlsx` | Blind human coding of the 60-comment evaluation set |
| `reddit_eval_by_comment.csv` | GPT and human labels side by side for the 60 evaluation comments |
| `results/*.json` | Fine-tuned model results and the hidden-category test |

</details>

---

## Limitations and next steps

| Limitations | Next steps |
|---|---|
| Human test set is 60 Reddit comments (planned 350 Pittsburgh + 200–300 Reddit) | Larger human test sets and inter-coder agreement |
| Some Reddit test labels come from GPT | Contrastive cross-platform training |
| Transformers trained on a laptop CPU: 1–2 epochs, 128 tokens, one seed | Larger Qwen2.5 models (3B, 7B) with LoRA on a GPU, more seeds |
| Request + place pairs only 0.42 F1 | Dedicated place extraction |
| Pushshift ends in 2016; lowercase text; Toronto 382 vs Pittsburgh 41 kept comments | Fresher data from more cities |
| Reddit is not a representative sample of riders | Add fares and safety to the taxonomy and validate with planners |

---

## License

The code is released under the MIT License (see `LICENSE`). The license covers the code only; the
Reddit comments in the data files remain subject to Reddit’s terms.

## Author

**Syeda Tamzida Akter**, Department of Civil, Environmental and Architectural Engineering,
Worcester Polytechnic Institute.

## Contributors

| Contributor | Role |
|---|---|
| **[Vincent Nyamollo](https://github.com/vnyamollo)** | CS554 project teammate, Worcester Polytechnic Institute |
| **[Dr. Lindsay Graff](https://github.com/lgraff)** | Research advisor, Worcester Polytechnic Institute |
