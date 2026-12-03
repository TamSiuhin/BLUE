# Simply (trimmed copy)

This folder is a trimmed copy of [google-deepmind/simply](https://github.com/google-deepmind/simply)
(Apache-2.0), close to v0.3.0. BLUE only needs its transformer, sampling, RL
loss, sharding and checkpoint code.

Changes with respect to upstream:

- Removed: TFDS/SeqIO data pipelines, math evaluations, tool use, and all the
  experiment configs and model families that BLUE does not use.
- `config_lib.py`: kept the Gemma 3 and Qwen 3 architectures; added
  `Qwen0p6BV3Emb`, `Gemma1BV3IT` and `Gemma4BV3IT`.
- `data_lib.py`: only JSON data sources; vocabularies are loaded on first use.
- `rl_lib.py`: added REINFORCE++ advantages, a choice of KL estimators and the
  importance-weighted KL term; removed the generic RL loop, which
  `blue/profiler_trainer.py` replaces.
- `model_lib.py`: `TransformerLM.apply` can return the final hidden states.
- `utils/sharding.py`: ragged all-gather helpers.
- `utils/tokenization.py`: reads SentencePiece files without SeqIO.
- `utils/lm_format.py`: added `PlainText` and `Qwen3NoThinkChat`.
- Small fixes in `utils/checkpoint_lib.py` (serialized saves, resharding on
  load), `utils/sampling_lib.py` (padding id, optional BOS, registries),
  `utils/pytree.py` (`trim_none`) and `utils/experiment_helper.py` (JSON
  default, quieter record logging).
