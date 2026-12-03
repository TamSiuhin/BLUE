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
"""Parsing of the judge's 1-10 profile quality scores (RLAIF baseline)."""

import re


_NUMBER = re.compile(r'\d+(?:\.\d+)?')


def parse_score(
    response: str, score_min: float = 1.0, score_max: float = 10.0
) -> float | None:
  """Extracts the first number and maps [score_min, score_max] to [0, 1]."""
  match = _NUMBER.search(response)
  if match is None:
    return None
  score = min(max(float(match.group()), score_min), score_max)
  return (score - score_min) / (score_max - score_min)
