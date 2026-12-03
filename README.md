<div align="center">

<h1>🔵 BLUE</h1>

<h3>Bridging Textual Profiles and Latent User Embeddings for Personalization</h3>

<p>
  <b>Zhaoxuan Tan</b><sup>1</sup> &nbsp;·&nbsp;
  <b>Xiang Zhai</b><sup>2</sup> &nbsp;·&nbsp;
  <b>Yan Zhu</b><sup>2</sup> &nbsp;·&nbsp;
  <b>Meng Jiang</b><sup>1</sup> &nbsp;·&nbsp;
  <b>Mohamed Hammad</b><sup>2</sup>
  <br>
  <sup>1</sup>University of Notre Dame &nbsp;&nbsp; <sup>2</sup>Google
</p>

<p>
  <a href="https://arxiv.org/abs/2605.06981"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2605.06981-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white"></a>
  <a href="#-citation"><img alt="NeurIPS 2026" src="https://img.shields.io/badge/NeurIPS-2026-6f42c1?style=for-the-badge"></a>
  <a href="https://github.com/jax-ml/jax"><img alt="JAX" src="https://img.shields.io/badge/built_with-JAX-2a78d6?style=for-the-badge"></a>
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache_2.0-3da639?style=for-the-badge"></a>
</p>

<p>
  <a href="#-how-it-works">How it works</a> •
  <a href="#-results">Results</a> •
  <a href="#-quick-start">Quick start</a> •
  <a href="#-models-and-data">Models and data</a> •
  <a href="#-training">Training</a> •
  <a href="#-evaluation">Evaluation</a> •
  <a href="#-citation">Citation</a>
</p>

<img src="assets/teaser.png" width="82%" alt="The generative profiler denoises the user history into a textual profile for the embedding model, which returns a latent space reward.">

</div>

<br>

**User embeddings** retrieve well but nobody can read them. **Textual profiles** are readable, but there is no direct signal to train them with. BLUE trains an LLM profiler with reinforcement learning, and lets an embedding model say how good each profile is:

- 📝 **Readable.** A user is a short text that people can inspect and other LLMs can use.
- 🎯 **Trained for retrieval.** The profile is rewarded for moving the user closer to the next item and away from the others.
- 🌍 **Transfers across domains.** Trained on Amazon Clothing only, then applied zero-shot to Books, Electronics, Sports and Google Local.
- 🧩 **Works with a frozen embedding model.** Training the embedding model on the profiles improves four of the five datasets further (not Books).

## 🧠 How it works

<div align="center">
<img src="assets/overview.png" width="95%" alt="Overview of BLUE. Top: the profiler is trained with a next-item prediction reward and an InfoNCE reward. Bottom: the embedding model is trained on the profiles of the frozen profiler.">
</div>

### Stage 1 · Train the profiler 🔥 with a frozen embedding model 🧊

The profiler reads the history of user $u$ and writes a profile $p_u$. The embedding model encodes two views of the user:

```math
e_u^{(1)} = \mathrm{Emb}(\text{10 recent interactions} \,\Vert\, p_u), \qquad e_u^{(2)} = \mathrm{Emb}(p_u)
```

Each view gets an InfoNCE reward in both directions: does the user retrieve the next item, and does the next item retrieve the user?

```math
R_{\mathrm{avg}}(e) = \tfrac{1}{2}\big(R_{U \to I}(e) + R_{I \to U}(e)\big), \qquad
R_{\mathrm{emb}} = R_{\mathrm{avg}}(e_u^{(1)}) + R_{\mathrm{avg}}(e_u^{(2)})
```

A text-space reward checks that the profile is also useful as text. The profiler has to pick the next item in a multiple choice question, given only its profile:

```math
R_{\mathrm{final}} = R_{\mathrm{emb}} + R_{\mathrm{text}}, \qquad
R_{\mathrm{text}} = \mathbf{1}[\text{the answer is correct}]
```

The profiler maximizes $R_{\mathrm{final}}$ with GRPO.

### Stage 2 · Train the embedding model 🔥 with a frozen profiler 🧊 (optional)

Supervised contrastive learning (SCL) on the histories and profiles, with $L_{\mathrm{emb}} = L_{U \to I} + L_{I \to U}$.

## 📊 Results

> [!NOTE]
> All the numbers in this section are **reported in the paper**. They were not produced with this cleaned-up code; see [Status](#-status).

Every test user has 1 positive item and 99 random negatives. With a frozen embedding model, BLUE is the best on all five datasets:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results_dark.svg">
  <img src="assets/results_light.svg" width="100%" alt="NDCG@10 with a frozen embedding model, on five datasets. BLUE has the highest value on each of them. The table below has all the numbers.">
</picture>

<details>
<summary><b>Table: frozen embedding model</b> (NDCG@10 / Recall@10)</summary>
<br>

| User context | Clothing | Books | Electronics | Sports | Google |
| :-- | :-: | :-: | :-: | :-: | :-: |
| 10 history | .085 / .168 | .109 / .215 | .086 / .177 | .125 / .246 | .197 / .342 |
| 10 history + Base profile | .137 / .255 | .277 / .442 | .114 / .237 | .180 / .345 | .226 / .387 |
| 10 history + RLAIF profile | .135 / .252 | .252 / .412 | .128 / .250 | .180 / .208 | .231 / .393 |
| 10 history + RLPF profile | .128 / .244 | .244 / .401 | .129 / .246 | .177 / .331 | .234 / .394 |
| 10 history + LangPTune profile | .153 / .269 | .279 / .453 | .123 / .247 | .187 / .363 | .250 / .415 |
| BLUE profile alone | .143 / .266 | .291 / .466 | .130 / .250 | .196 / .368 | .202 / .367 |
| 🔵 **10 history + BLUE profile** | **.173 / .306** | **.329 / .516** | **.143 / .267** | **.198 / .376** | **.264 / .436** |

Table 2 of the paper, which also has the other methods without history.

</details>

<details>
<summary><b>Table: embedding model trained on Clothing</b> (NDCG@10 / Recall@10)</summary>
<br>

| Method | Clothing (source) | Books | Electronics | Sports | Google |
| :-- | :-: | :-: | :-: | :-: | :-: |
| SASRec-Sem | .259 / **.526** | .159 / .371 | .128 / .287 | .180 / .384 | .167 / .340 |
| Bert4Rec-Sem | **.267** / .512 | .176 / .367 | .121 / .272 | .156 / .324 | .123 / .278 |
| UniSRec | .257 / .515 | .149 / .343 | .125 / .287 | .176 / .368 | .162 / .339 |
| 10H + SCL | .208 / .366 | .298 / .465 | .168 / .298 | .227 / .413 | .280 / .446 |
| Base + SCL | .210 / .365 | .311 / .483 | .181 / .312 | .235 / .418 | .278 / .448 |
| RLAIF + SCL | .185 / .317 | **.330 / .500** | .160 / .287 | .226 / .403 | .226 / .404 |
| RLPF + SCL | .210 / .370 | .301 / .463 | .166 / .288 | .229 / .410 | .284 / .457 |
| LangPTune + SCL | .215 / .364 | .304 / .473 | .174 / .301 | .236 / .422 | .293 / .460 |
| 🔵 **BLUE + SCL** | .240 / .406 | .323 / **.500** | **.186 / .325** | **.238 / .424** | **.308 / .484** |

Table 3 of the paper. The sequential recommenders are ahead on Clothing, the domain they were trained on, and behind BLUE + SCL on the other four.

</details>

<details>
<summary><b>Table: personalized question answering</b> (next-item accuracy ↑ / rating MAE ↓)</summary>
<br>

| Context | Clothing | Books | Electronics | Sports | Google |
| :-- | :-: | :-: | :-: | :-: | :-: |
| All history | .438 / 1.047 | .592 / **.864** | .515 / 1.102 | .556 / 1.040 | .221 / **.835** |
| 10 history | .430 / 1.263 | .595 / 1.026 | .423 / 1.238 | .460 / 1.210 | .283 / 1.075 |
| 10 history + Base | .504 / 1.236 | .602 / 1.237 | .483 / 1.351 | .532 / 1.192 | .386 / 1.547 |
| 10 history + RLAIF | .493 / 1.409 | .598 / 1.308 | .498 / 1.484 | .547 / 1.378 | .385 / 1.737 |
| 10 history + RLPF | .526 / 1.240 | .612 / 1.164 | .521 / 1.326 | .564 / 1.152 | .369 / 1.532 |
| 10 history + LangPTune | .442 / 1.170 | .636 / 1.151 | .496 / 1.283 | .567 / 1.132 | .454 / 1.402 |
| 🔵 **10 history + BLUE** | **.557 / 1.020** | **.669** / .867 | **.545 / 1.093** | **.592 / .876** | **.510** / 1.109 |

Table 4 of the paper. A frozen Gemma3-12B-it answers the questions.

</details>

<details>
<summary><b>Table: ablation</b> (NDCG@10 for retrieval, next-item accuracy for QA)</summary>
<br>

| Variant | Clothing | Books | Google | Clothing QA | Books QA | Google QA |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| 🔵 **BLUE** | .173 | **.329** | .264 | **.557** | **.669** | **.510** |
| without $R_{\mathrm{emb}}$ | .136 | .252 | .230 | .501 | .619 | .405 |
| without $R_{\mathrm{text}}$ | .172 | **.329** | **.265** | .510 | .633 | .484 |
| without $e_u^{(1)}$ | .171 | .323 | .253 | .534 | .635 | .466 |
| without $e_u^{(2)}$ | .161 | .292 | .253 | .529 | .628 | .421 |
| without $R_{U \to I}$ | .134 | .252 | .230 | .515 | .628 | .441 |
| without $R_{I \to U}$ | .162 | .285 | .241 | .524 | .634 | .451 |
| REINFORCE++ instead of GRPO | **.176** | .326 | .249 | .542 | .632 | .493 |

Table 6 of the paper. The embedding-space reward drives retrieval; the text-space reward mostly helps question answering.

</details>

## 🚀 Quick start

Python 3.11 or newer.

```bash
git clone https://github.com/TamSiuhin/BLUE.git
cd BLUE
pip install -e .            # CPU
# pip install -e ".[cuda]"  # NVIDIA GPU
# pip install -e ".[tpu]"   # Cloud TPU
```

**Try the whole pipeline on a laptop.** This runs both stages and the evaluation with tiny random models on the synthetic users in [`examples/toy`](examples/toy). No download is needed, and it takes about a minute. The metrics mean nothing; it only shows that everything works.

```bash
python -m blue.main --experiment_config BlueToy    --experiment_dir /tmp/blue_toy/stage1
python -m blue.main --experiment_config BlueToySCL --experiment_dir /tmp/blue_toy/stage2
python -m blue.evaluate --toy
```

## 📦 Models and data

### Models

| Role | Model | Config |
| :-- | :-- | :-- |
| Profiler | [Gemma3-1B-it](https://huggingface.co/google/gemma-3-1b-it) | `Gemma1BV3IT` |
| Profiler (Appendix C) | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | `Qwen1p7BV3` |
| Embedding model | [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | `Qwen0p6BV3Emb` |
| Judge for RLAIF and RLPF | [Gemma3-4B-it](https://huggingface.co/google/gemma-3-4b-it) | `Gemma4BV3IT` |

Convert the Hugging Face checkpoints to Orbax once. Gemma is gated: accept its license on the model page and run `hf auth login` first.

```bash
python scripts/convert_hf_checkpoint.py Qwen/Qwen3-Embedding-0.6B Qwen0p6BV3Emb
python scripts/convert_hf_checkpoint.py google/gemma-3-1b-it Gemma1BV3IT
```

The Gemma tokenizer goes into the vocabulary folder. The Qwen one is downloaded on first use.

```bash
hf download google/gemma-3-1b-pt tokenizer.model --local-dir ~/.cache/simply/vocabs
mv ~/.cache/simply/vocabs/tokenizer.model ~/.cache/simply/vocabs/gemma3_cleaned_262144_v2.spiece.model
```

<details>
<summary><b>Change where things are stored</b></summary>
<br>

| Variable | Default |
| :-- | :-- |
| `SIMPLY_MODELS` | `~/.cache/simply/models/` |
| `SIMPLY_VOCABS` | `~/.cache/simply/vocabs/` |
| `SIMPLY_DATASETS` | `~/.cache/simply/datasets/` |
| `SIMPLY_QWEN3_VOCAB` | `Qwen/Qwen3-Embedding-0.6B` |

</details>

### Data

The processed data of the paper is on Hugging Face: 🤗 [**Zhaoxuan/ProfileOpt**](https://huggingface.co/datasets/Zhaoxuan/ProfileOpt), built from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) and Google Local Reviews (New York). Download what BLUE uses (4.2 GB):

```bash
hf download Zhaoxuan/ProfileOpt --repo-type dataset --local-dir ~/.cache/simply/datasets/ProfileOpt \
  --include "processed/test_*core_*_99neg_multipossplit_ids.json" \
  --include "processed/*_short_id2doc.json" \
  --include "processed/train_5core_Clothing_Shoes_and_Jewelry_500neg_multipossplit_ids.json"
```

> [!NOTE]
> The dataset is private for now. Run `hf auth login` with an account that can read it.

BLUE reads these files directly; the datasets are named `simply_json:blue_{domain}_{train,test}`.

| Domain | `{stem}` | Test users | Training examples |
| :-- | :-- | --: | --: |
| `clothing` | `5core_Clothing_Shoes_and_Jewelry` | 1,209 | 106,946 |
| `books` | `5core_Books` | 1,252 | 44,420 |
| `electronics` | `5core_Electronics` | 1,256 | 58,422 |
| `sports` | `5core_Sports_and_Outdoors` | 1,295 | 22,673 |
| `google` | `10core_New_York` | 1,338 | 100,000 |

- **Test:** `test_{stem}_99neg_multipossplit_ids.json`, with 1 positive and 99 negatives per user.
- **Train:** `train_{stem}_500neg_multipossplit_ids.json`, with 500 negatives per example; the reward of stage 1 samples 128 of them. Except for Sports, the file is larger than the training set of the paper, so BLUE keeps a fixed random subset of the size in Table 1. The paper only trains on Clothing; the other training files are on the Hub too.
- **Items:** `{stem}_short_id2doc.json`, as in the paper: empty fields are left out and long descriptions are cut.
- **Prompts:** Google Local has its own: the profiler is told about places to visit, and the embedding model retrieves places instead of items.

<details>
<summary><b>Use your own data</b></summary>
<br>

A split is a JSON list of users, next to an `id2doc.json` that maps item ids to item texts. Besides the format of ProfileOpt, BLUE reads a simpler one, used in [`examples/toy`](examples/toy):

```jsonc
// train.json, test.json
{
  "uid": "train-0",                                            // optional
  "history": ["[Watering Can | 5.0]", "[Cold Brew Jar | 2.0]"], // [title | rating], oldest first
  "positive": "item025",                                       // the next item
  "negative": ["item023", "item002"]                           // sampled negatives
}

// id2doc.json
{
  "item025": "Product Item Title: ...\n\nProduct Item Description: ...\n\nProduct Item Features: ..."
}
```

Add a split with `register_dataset(name, path)` in [`blue/data.py`](blue/data.py). [`scripts/make_toy_data.py`](scripts/make_toy_data.py) is a complete example of writing this format.

</details>

<details>
<summary><b>Dataset statistics in the paper</b></summary>
<br>

| | Items | Users | Average length | Examples |
| :-- | --: | --: | --: | --: |
| **Train** | | | | |
| Clothing | 983,565 | 79,897 | 22.10 | 106,946 |
| Books | 746,516 | 31,060 | 26.66 | 44,420 |
| Electronics | 534,876 | 42,310 | 25.52 | 58,422 |
| Sports | 205,036 | 14,529 | 22.98 | 22,673 |
| Google | 420,373 | 72,273 | 67.19 | 100,000 |
| **Test** | | | | |
| Clothing | 131,693 | 1,209 | 22.90 | 1,209 |
| Books | 141,357 | 1,252 | 31.39 | 1,252 |
| Electronics | 126,392 | 1,256 | 27.30 | 1,256 |
| Sports | 98,911 | 1,295 | 24.06 | 1,295 |
| Google | 136,037 | 1,338 | 74.90 | 1,338 |

</details>

## 🔥 Training

```bash
EXP=$HOME/exp

# Stage 1: train the profiler.
python -m blue.main --experiment_config BlueGemma1B --experiment_dir $EXP/blue

# Stage 2: train the embedding model on the profiles of stage 1.
python -m blue.main --experiment_config BlueSCL --experiment_dir $EXP/blue_scl \
  --set profiler.init_ckpt_dir=$EXP/blue/checkpoints
```

Running a command again resumes from the last checkpoint. TensorBoard logs are in `$EXP/*/tb_log`.

The default hyperparameters follow Appendix E: learning rate 1e-6, 64 users × 8 profiles per step, 128 negatives, KL weight 0.01, τ = 0.07 and one epoch. The paper used 64 TPU v6e chips. `--set` overrides any field of a config, and `--mesh_shape`, `--dcn_mesh_shape` and `--multi_host` control the devices.

> [!TIP]
> The flash attention kernels only run on TPU. On a GPU, turn them off and use smaller batches. Such a run differs from the paper, and has not been tested:
> ```bash
> python -m blue.main --experiment_config BlueGemma1B --experiment_dir $EXP/blue \
>   --set use_flash_attention=False --set batch_size=8 --set train_batch_size=64 \
>   --set logprobs_microbatch_size=8
> ```

### From the paper to a command

All the experiments are in [`blue/configs.py`](blue/configs.py).

| Experiment | `--experiment_config` | Extra flags |
| :-- | :-- | :-- |
| 🔵 **BLUE** | `BlueGemma1B` | |
| BLUE with Qwen3-1.7B | `BlueQwen1p7B` | |
| 🔵 **BLUE + SCL** | `BlueSCL` | `--set profiler.init_ckpt_dir=...` |
| **Baselines** | | |
| LangPTune | `LangPTuneGemma1B` | |
| RLAIF | `RLAIFGemma1B` | |
| RLPF | `RLPFGemma1B` | |
| LangPTune, RLAIF or RLPF + SCL | `BlueSCL` | `--set profiler.init_ckpt_dir=...` |
| Base + SCL | `BaseSCL` | |
| 10H + SCL | `HistorySCL` | |
| **Ablations** | | |
| without $R_{\mathrm{emb}}$ | `BlueGemma1BNoEmb` | |
| without $R_{\mathrm{text}}$ | `BlueGemma1BNoText` | |
| without $e_u^{(1)}$ | `BlueGemma1B` | `--set reward.history_profile_weight=0` |
| without $e_u^{(2)}$ | `BlueGemma1B` | `--set reward.profile_weight=0` |
| without $R_{U \to I}$ | `BlueGemma1B` | `--set reward.use_user_to_item=False` |
| without $R_{I \to U}$ | `BlueGemma1B` | `--set reward.use_item_to_user=False` |
| REINFORCE++ | `BlueGemma1BReinforcePP` | |

## 🔎 Evaluation

`blue.evaluate` writes the profiles of the test users, ranks their items, and reports MRR, and NDCG and Recall at 1, 5 and 10. With `--output_dir` it also saves the profiles.

```bash
# 10 history + BLUE profile, frozen embedding model.
python -m blue.evaluate --profiler_ckpt_dir $EXP/blue/checkpoints --output_dir $EXP/blue/eval

# BLUE + SCL.
python -m blue.evaluate --profiler_ckpt_dir $EXP/blue/checkpoints \
  --embedder_ckpt_dir $EXP/blue_scl/checkpoints --output_dir $EXP/blue_scl/eval
```

| Setting | Flags |
| :-- | :-- |
| 10 history + Base profile | none |
| 10 history, no profile | `--profiler=` |
| Profile alone | `--recent_interactions=0` |
| Some of the datasets | `--datasets=simply_json:blue_books_test,simply_json:blue_sports_test` |
| Qwen3-1.7B profiler | `--profiler=Qwen1p7BV3 --lm_format=Qwen3NoThinkChat` |

## 🗂 Repository layout

```
BLUE/
├── blue/                    The method
│   ├── main.py              Trains both stages
│   ├── evaluate.py          Evaluates retrieval
│   ├── configs.py           One config per experiment
│   ├── profiler_trainer.py  Stage 1: GRPO
│   ├── scl_trainer.py       Stage 2: contrastive learning
│   ├── rewards.py           The embedding-space rewards, in plain NumPy
│   ├── reward_fns.py        BLUE, LangPTune, RLAIF and RLPF
│   ├── mcq.py, judge.py     Next-item questions and LLM judges
│   ├── embedding.py         Embedding model
│   ├── prompts.py           Every prompt
│   └── data.py              Data format
├── simply/                  Trimmed copy of Simply: models, sampling, RL loss
├── scripts/                 Checkpoint conversion and toy data
├── examples/toy/            Synthetic users
└── tests/
```

To read the code, start with [`rewards.py`](blue/rewards.py), then [`reward_fns.py`](blue/reward_fns.py) and [`profiler_trainer.py`](blue/profiler_trainer.py).

## 🧪 Status

This is a cleaned-up version of the research code.

| Status | What |
| :-- | :-- |
| ✅ **Tested** | Unit tests; both stages, resuming and evaluation with toy models on CPU, with 1 and 4 (simulated) devices; converted tiny Gemma 3 and Qwen 3 models match Hugging Face |
| ⚠️ **Not tested yet** | Pretrained weights, real GPUs and TPUs, several hosts, and the results of the paper |
| ❌ **Not included** | Preprocessing of the raw reviews (its output is [on the Hub](https://huggingface.co/datasets/Zhaoxuan/ProfileOpt)), the question answering evaluation with Gemma3-12B-it, the sequential recommenders (SASRec, Bert4Rec, UniSRec), and trained checkpoints |

```bash
pip install -e ".[dev]"
pytest
```

<details>
<summary><b>Implementation notes</b></summary>
<br>

- **History.** The profiler reads the whole history. If the prompt is too long, the oldest interactions are dropped. Only $e_u^{(1)}$ is limited to the 10 most recent interactions.
- **Negatives.** $R_{U \to I}$ uses the sampled negatives and the next items of the other users in the batch. $R_{I \to U}$ uses the profiles of the other users. Users with the same next item are never negatives of each other.
- **$R_{I \to U}$** is InfoNCE, as in the paper. `--set reward.item_to_user_formulation=margin` gives the similarity margin of an earlier version.
- **Length penalty.** The paper has none, so it is off. `--set reward.overlong_buffer=512` penalizes profiles that get close to the length limit.
- **Embedding input.** It ends with `<|endoftext|>`, like the official tokenizer of Qwen3-Embedding.
- **Prompts for Google Local.** The profile prompt and the embedding instruction are about places (`source='google'` in [`blue/data.py`](blue/data.py)). The next-item questions of $R_{\mathrm{text}}$ and the judges keep the product wording; they are only used in training, which is on Clothing.
- **Discarded samples.** Truncated profiles, and users whose profiles all get the same reward, are left out of the update. See `filter_truncated` and `filter_zero_variance`.

</details>

## 📚 Citation

```bibtex
@misc{tan2026bridging,
  title         = {Bridging Textual Profiles and Latent User Embeddings for Personalization},
  author        = {Tan, Zhaoxuan and Zhai, Xiang and Zhu, Yan and Jiang, Meng and Hammad, Mohamed},
  year          = {2026},
  eprint        = {2605.06981},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR}
}
```

## 🙏 Acknowledgements

BLUE is built on [Simply](https://github.com/google-deepmind/simply) by Google DeepMind; [`simply/README.md`](simply/README.md) lists our changes. The contrastive rewards started from ideas in [GRACE](https://arxiv.org/abs/2510.04506), and [LangPTune](https://arxiv.org/abs/2410.18870) is one of the baselines.

The code is released under the [Apache 2.0 license](LICENSE). Models and datasets have their own licenses.

<div align="center">
<br>
<sub>If BLUE helps your research, a ⭐ and a citation are very welcome.</sub>
</div>
