# Open-World Transit Feedback from Reddit

Collecting, filtering, and labeling Reddit comments about public transit from many cities, so that a
model can learn **what riders ask for, where they need it, and which concerns fall outside a fixed
category list**.

Course project for CS554 Natural Language Processing (Prof. Xiaozhong Liu), Worcester Polytechnic
Institute, Fall 2026. Team: Syeda Tamzida Akter and Vincent Nyamollo.

**Research question:** when a rider comment does not fit the taxonomy, is it a genuinely new need
(semantic novelty) or a familiar need written in Reddit style (domain shift)?

## Motivation

Transit agencies receive large volumes of rider feedback, and LLM pipelines can now classify it into
request types. Two gaps remain:

1. **Generality.** Models built on one agency's comments learn that city's place names and writing
   style. Reddit discussions from many cities add informal language and different networks.
2. **Open-world concerns.** A fixed category list misses needs riders actually raise (for example
   personal safety, driver behaviour, or fares). These should be captured and reviewed, not forced
   into the nearest category.

## Pipeline

```
Pushshift Reddit comments (Hugging Face)
        |  1. get_reddit.py          select subreddits + transit keywords, month by month
        v
reddit_transit_all.csv  (41,907 comments)
        |  2. filter_relevance.py    GPT screen: transit request or concern?  KEEP / DROP
        v
reddit_transit_concerns.csv
        |  3. label_reddit.py        GPT labels: status, request types, evidence quote,
        |                            location + location role, outside-taxonomy concerns
        v
reddit_labels_v3.jsonl  ->  filter_feedback.py  (in taxonomy / outside taxonomy / dropped)
        |
        +-- 4. score_reddit_eval.py     compare GPT labels with blind human coding
        +-- 5. discover_categories.py   group outside-taxonomy concerns into candidate new categories
        +-- 6. experiments/             TF-IDF baselines, domain shift, novelty detection + calibration
        +-- 7. models/                  fine-tuned DistilRoBERTa, RoBERTa-base and Qwen2.5-0.5B (LoRA)
```

## Scripts

| Step | Script | What it does |
|---|---|---|
| 0 | `list_months.py` | Lists the monthly files available in the Pushshift dataset |
| 1 | `get_reddit.py` | Downloads one month at a time, keeps selected subreddits and comments matching transit keywords, deletes the raw file |
| 1 | `combine.py` | Merges monthly files, removes duplicates, rejoins split punctuation |
| 1 | `check_results.py` | Quick look at a monthly file (counts, sample comments) |
| 2 | `filter_relevance.py` | Short, low-token GPT screen, 20 comments per call; keeps anything with a transit request or concern, and keeps when unsure |
| 3 | `label_reddit.py` | Detailed labeling: feedback status (IN_TAXONOMY / OUTSIDE_TAXONOMY / NOT_RELEVANT_FEEDBACK), one request per distinct concern, verbatim evidence quote, location and location role |
| 3 | `filter_feedback.py` | Splits labeled comments into in-taxonomy, outside-taxonomy, and dropped |
| 4 | `score_reddit_eval.py` | Precision / recall / F1 for feedback detection, request types, request-location pairs, and outside-taxonomy concerns against blind human coding |
| 5 | `discover_categories.py` | Embeds outside-taxonomy concerns, clusters them, and compares a plain naming baseline with a taxonomy-aware review that decides new category / existing category / not a transit concern, then merges near-duplicates |
| — | `show_comments.py` | Prints labeled comments in a readable form (`in`, `outside`, `dropped`, `all`) |
| 6 | `experiments/exp_all.py` | TF-IDF + logistic regression: relevance filter trained on GPT labels (vs keyword rule), and category classification under domain shift (Pittsburgh only, Reddit only, both) |
| 6 | `experiments/human_a.py` | Scores every relevance filter against the 60 hand-coded comments |
| 6 | `experiments/novelty.py` | Novelty detection: confidence threshold vs distance to category centroid vs 10-nearest-neighbour distance, with Pittsburgh vs Reddit-calibrated thresholds |
| 6 | `experiments/prep_colab.py` | Builds the training files for `models/` with the same splits |
| 7 | `models/train_roberta.py` | Fine-tunes DistilRoBERTa for relevance and categories, then runs the novelty detectors in its embedding space |
| 7 | `models/train_llm.py` | Same experiments with full RoBERTa-base (all weights) and the Qwen2.5-0.5B LLM with LoRA adapters (`python models/train_llm.py all`) |
| 7 | `models/heldout_test.py` | Simulated unknown categories: hides each of three category groups during training and tests whether each detector flags them |
| 7 | `models/RoBERTa_transit_finetune.ipynb` | Google Colab (GPU) version of the RoBERTa training |

### Design choices

- **Evidence-grounded extraction.** Every extracted request must quote the comment. Quotes are checked
  against the text; unsupported items are flagged for review, not silently dropped.
- **Three-way status.** Off-topic text is separated from real concerns that the taxonomy does not cover,
  so new concerns are kept for category discovery.
- **Request-location pairs.** Each request carries its own location as written and a role
  (problem location, origin, destination, requested location, route, systemwide).
- **Versioned prompts.** Each prompt version writes its own output files so results stay comparable.
- **Standard-library HTTP.** Scripts that call the OpenAI API use only the Python standard library.

## Data

- Source: [`fddemarco/pushshift-reddit-comments`](https://huggingface.co/datasets/fddemarco/pushshift-reddit-comments)
  on Hugging Face (monthly Parquet files, January 2012 to February 2016).
- Subreddits: r/pittsburgh, r/transit, r/seattle, r/chicago, r/boston, r/nyc, r/sanfrancisco,
  r/bayarea, r/washingtondc, r/philadelphia, r/portland, r/toronto, r/losangeles, r/urbanplanning.
- Months used so far: 2015-03, 2015-06, 2015-09, 2015-12, 2016-01, 2016-02
  (2016-02 covers only r/pittsburgh and r/transit).
- The text in this dataset is lowercase with punctuation split into tokens; usernames are not kept.

### Files included

| File | Contents |
|---|---|
| `reddit_data/reddit_transit_YYYY-MM.csv` | Keyword-matched comments per month |
| `reddit_transit_all.csv` | All months combined and cleaned (41,907 comments) |
| `Reddit_Transit_Exploration.xlsx` | Keyword-rule exploration: comment types and places by city |
| `pilot_300.csv` | Stratified pilot sample (294 comments, 21 per subreddit) |
| `reddit_labels.jsonl`, `_v2`, `_v3` | GPT labels for three prompt versions (v1/v2: pilot rows 0-19, v3: rows 20-79) |
| `reddit_request_pairs*.csv` | The same labels flattened to one row per request or concern |
| `relevance.jsonl`, `reddit_transit_concerns.csv` | Relevance filter on 3,000 comments and the 1,574 kept comments |
| `discovered_categories.csv`, `concern_assignments.csv` | Category discovery on all 202 outside-taxonomy concerns (38 groups) |
| `Reddit_Hand_Coding_60.xlsx` | Blind human coding of the 60-comment evaluation set (completed) |
| `reddit_eval_by_comment.csv` | GPT labels and human labels side by side for the 60 evaluation comments |
| `results/*.json` | Results of the fine-tuned models (DistilRoBERTa, RoBERTa-base, Qwen2.5-0.5B) and of the hidden-category test |

The taxonomy definitions (`taxonomy_v2.py`) are not included. Reddit content remains subject to
Reddit's terms; keep this repository private unless redistribution is permitted.

## Results

All filtering and labeling scores are measured on the 60 hand-coded evaluation comments, which were
never used to tune prompts or train models. Domain-shift test labels on Reddit come from GPT, because
only 18 hand-coded comments contain in-taxonomy requests.

**Relevance filter (F1, is this rider feedback?)**

| Keyword rule | TF-IDF + LR | DistilRoBERTa | RoBERTa-base | Qwen2.5-0.5B + LoRA | GPT filter | GPT detailed |
|---|---|---|---|---|---|---|
| 0.69 | 0.81 | 0.77 | **0.82** | 0.78 | 0.81 | 0.87 |

All local models were trained only on 2,940 GPT filter labels; fine-tuned RoBERTa-base matches the
GPT filter with no API cost.

**GPT extraction vs human coding:** feedback detection 0.87 F1 · category + subtype 0.71 ·
outside-taxonomy concerns 0.70 · request + place pairs 0.42 · same 3-way status on 48 of 60 ·
45 of 45 evidence quotes found word for word.

**Domain shift (category micro F1)**

| Model | Pittsburgh-trained → Pittsburgh | → Reddit | + 112 Reddit comments → Reddit |
|---|---|---|---|
| TF-IDF + LR | 0.77 | 0.42 | 0.48 |
| DistilRoBERTa | 0.80 | 0.34 | 0.42 |
| RoBERTa-base | 0.81 | 0.38 | **0.53** |
| Qwen2.5-0.5B + LoRA | 0.77 | 0.30 | 0.38 |

The models that fit the formal Pittsburgh comments best lose the most on Reddit; a small amount of
Reddit data recovers part of the gap.

**Novelty detection and domain calibration.** Each platform gets its own threshold: the 95th
percentile of novelty scores on known (in-taxonomy) comments from that platform (54 Reddit comments
are enough). With the Pittsburgh threshold, up to 36% of in-taxonomy Reddit requests are falsely
flagged as new; with the Reddit-calibrated threshold, 3-10%. Distance-based detectors are near chance
in word space (Reddit AUROC 0.46-0.51) but reach 0.67 with 10-nearest-neighbour distance in the
fine-tuned transformer space (hidden-category test with DistilRoBERTa, Reddit with RoBERTa-base).
The taxonomy-aware GPT review finds 62% of new concerns at a 6% false-alarm rate.

**Category discovery (202 outside-taxonomy concerns):** 38 groups → 27 pass the taxonomy-aware
review (5 map to existing subtypes, 5 are not transit concerns, 1 too vague) → 17 after merging
near-duplicates → 6 candidates with at least 5 concerns: fares, payment and affordability (53),
safety and security (28), infrastructure upkeep (13), operational safety (11), travel time (7),
passenger conduct (7). About 20% of concerns first labeled outside the taxonomy fit an existing
subtype when checked one by one.

### Category discovery, animated

![23 outside-taxonomy concerns grouped into 14 clusters and reviewed against the taxonomy](figures/category_discovery.gif)

*(Animation of the earlier 23-concern test run.) The 23 outside-taxonomy concerns are grouped into 14 clusters, and each group is reviewed against the existing taxonomy: proposed as a new category (green), or rejected as not a transit concern or too vague (grey). One group (operator performance) is merged into onboard operations and conduct. Names and decisions come from `discovered_categories.csv`; dot positions are only for display. [MP4](figures/category_discovery.mp4) · made with `ONLY=discover python video/make_video.py . figures/category_discovery.mp4`.*

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
huggingface-cli login            # or: hf auth login  (needed to avoid rate limits when downloading)
```

Scripts that call GPT read the API key from the `OPENAI_API_KEY` environment variable or ask for it
with a hidden prompt. Never hard-code a key.

`label_reddit.py`, `score_reddit_eval.py`, and `discover_categories.py` require a taxonomy definition
file, `taxonomy_v2.py`, which is not part of this repository. The scripts in `experiments/` and
`models/` that use Pittsburgh comments also need that private data (`pittsburgh_results.jsonl`).

On Windows, if `pip.exe` is blocked use `python -m pip`; if the optional `kernels` package is blocked,
run `python -m pip uninstall -y kernels` (the training scripts do not need it). On a CPU,
`python models/train_llm.py all` takes about 5 hours.

## Next steps

1. Contrastive cross-platform training, and larger Qwen2.5 models (3B, 7B) with LoRA on a GPU.
2. Dedicated place extraction to lift the 0.42 request + place score.
3. Add fares and safety to the taxonomy and validate the new categories with planners.
4. Larger human test sets (Pittsburgh and Reddit), inter-coder agreement, and more random seeds.

## Limitations

- The Pushshift snapshot used here ends in February 2016, and the text is lowercased, which removes
  capitalization cues for place names.
- Training and evaluation labels come partly from GPT; human-coded comments are used only for testing,
  and the human test set is small (60 comments).
- Transformers were trained on a laptop CPU: 1-2 epochs, 128 tokens, one random seed.
- Toronto is over-represented (382 kept comments) and Pittsburgh under-represented (41).
- Reddit is not a representative sample of transit riders.

## License

The code is released under the MIT License (see `LICENSE`). The license covers the code only;
the Reddit comments in the data files remain subject to Reddit's terms.

## Authors

Syeda Tamzida Akter and Vincent Nyamollo, Worcester Polytechnic Institute.
Syeda Tamzida Akter is in the Department of Civil, Environmental and Architectural Engineering.
