# Copyright 2026 The BLUE Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Embedding-space rewards.

All functions work on the whole batch: N profile samples of B users, where
`user_index[n]` is the user of sample n. Embeddings are L2-normalized, so that
dot products are cosine similarities.
"""

from collections.abc import Sequence

import numpy as np


def _masked_logsumexp(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
  """Log-sum-exp over the last axis; -inf for rows without any masked-in entry."""
  x = np.where(mask, x, -np.inf)
  x_max = np.max(x, axis=-1, keepdims=True, initial=-np.inf)
  has_any = np.isfinite(x_max)
  shifted = np.where(mask & has_any, x - np.where(has_any, x_max, 0.0), -np.inf)
  with np.errstate(divide='ignore'):
    lse = np.log(np.sum(np.exp(shifted), axis=-1))
  return np.where(has_any[..., 0], x_max[..., 0] + lse, -np.inf)


def info_nce(
    positive: np.ndarray,
    negatives: np.ndarray,
    mask: np.ndarray,
    temperature: float,
) -> np.ndarray:
  """log[exp(pos/t) / (exp(pos/t) + sum_j exp(neg_j/t))]; 0 without negatives."""
  positive = np.asarray(positive, np.float64) / temperature
  negatives = np.asarray(negatives, np.float64) / temperature
  return positive - np.logaddexp(positive, _masked_logsumexp(negatives, mask))


def user_to_item_reward(
    user_embeddings: np.ndarray,  # [N, dim]
    user_index: np.ndarray,  # [N]
    positive_embeddings: np.ndarray,  # [B, dim]
    negative_embeddings: np.ndarray,  # [B, K, dim]
    negative_mask: np.ndarray,  # [B, K]
    *,
    temperature: float,
    same_item: np.ndarray | None = None,  # [B, B]
) -> np.ndarray:
  """R_{U->I}: does the user embedding retrieve the next item?

  Args:
    user_embeddings: Embeddings of the profile samples.
    user_index: User of each sample.
    positive_embeddings: Next item of each user.
    negative_embeddings: Sampled negative items of each user.
    negative_mask: Which negatives exist.
    temperature: InfoNCE temperature.
    same_item: If given, the next items of the other users in the batch are used
      as extra negatives, except where `same_item[i, j]`.

  Returns:
    One reward per sample.
  """
  positive = np.sum(user_embeddings * positive_embeddings[user_index], axis=-1)
  negatives = np.einsum(
      'nd,nkd->nk', user_embeddings, negative_embeddings[user_index]
  )
  mask = negative_mask[user_index]
  if same_item is not None:
    in_batch = user_embeddings @ positive_embeddings.T
    negatives = np.concatenate([negatives, in_batch], axis=-1)
    mask = np.concatenate([mask, ~same_item[user_index]], axis=-1)
  return info_nce(positive, negatives, mask, temperature)


def item_to_user_reward(
    user_embeddings: np.ndarray,  # [N, dim]
    user_index: np.ndarray,  # [N]
    positive_embeddings: np.ndarray,  # [B, dim]
    valid: np.ndarray,  # [N]
    *,
    temperature: float,
    same_item: np.ndarray,  # [B, B]
    formulation: str = 'info_nce',
) -> np.ndarray:
  """R_{I->U}: does the next item retrieve this user among all the others?

  Args:
    user_embeddings: Embeddings of the profile samples.
    user_index: User of each sample.
    positive_embeddings: Next item of each user.
    valid: Which samples can serve as negatives (e.g. not truncated).
    temperature: InfoNCE temperature.
    same_item: Users i and j have the same next item, including i == j. They are
      not negatives of each other.
    formulation: `info_nce` (Eq. 4 of the paper) or `margin` (similarity minus
      the mean similarity of the negatives, without temperature).

  Returns:
    One reward per sample.
  """
  similarity = positive_embeddings[user_index] @ user_embeddings.T  # [N, N]
  positive = np.diagonal(similarity)
  mask = ~same_item[user_index][:, user_index] & valid[None, :]
  if formulation == 'info_nce':
    return info_nce(positive, similarity, mask, temperature)
  if formulation == 'margin':
    count = np.sum(mask, axis=-1)
    mean = np.sum(similarity, axis=-1, where=mask) / np.maximum(count, 1)
    return np.where(count > 0, positive - mean, 0.0)
  raise ValueError(f'Unknown formulation: {formulation}')


def retrieval_ranks(
    user_embeddings: np.ndarray,  # [N, dim]
    positive_embeddings: np.ndarray,  # [N, dim]
    negative_embeddings: np.ndarray,  # [N, K, dim]
    negative_mask: np.ndarray,  # [N, K]
) -> np.ndarray:
  """1-based rank of the positive among the negatives (ties favor it)."""
  positive = np.sum(user_embeddings * positive_embeddings, axis=-1)
  negatives = np.einsum('nd,nkd->nk', user_embeddings, negative_embeddings)
  return 1 + np.sum((negatives > positive[:, None]) & negative_mask, axis=-1)


def ndcg_at_k(ranks: np.ndarray, k: int) -> np.ndarray:
  """NDCG@k with a single relevant item."""
  return np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0)


def retrieval_metrics(
    ranks: np.ndarray, topk: Sequence[int]
) -> dict[str, float]:
  """Recall@k, NDCG@k and MRR."""
  metrics = {'mrr': float(np.mean(1.0 / ranks))}
  for k in topk:
    metrics[f'recall@{k}'] = float(np.mean(ranks <= k))
    metrics[f'ndcg@{k}'] = float(np.mean(ndcg_at_k(ranks, k)))
  return metrics


def overlong_penalty(
    response_lengths: np.ndarray, *, max_length: int, buffer: int, factor: float
) -> np.ndarray:
  """Grows linearly from 0 to `factor` in the last `buffer` tokens."""
  if buffer <= 0:
    return np.zeros(response_lengths.shape)
  excess = response_lengths - (max_length - buffer)
  return factor * np.clip(excess / buffer, 0.0, 1.0)
