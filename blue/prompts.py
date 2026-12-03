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
"""Prompts from the paper, and helpers that fill them in."""

from collections.abc import Sequence
import re


# The prompts that depend on the data: 'amazon' for products and 'google' for
# places of Google Local Reviews.
SOURCES = ('amazon', 'google')

################################################################################
# Profile generation (Table 22).

PROFILE_INSTRUCTIONS = {
    'amazon': (
        'You are an expert recommendation system. The user history is provided'
        ' in the format of [product_name | rating], where rating=1 is the'
        ' lowest and rating=5 is the highest. Your task is to summarize the'
        ' user interest, preferences, and that can be directly used to predict'
        ' what product the user would likely to purchase next.'
    ),
    'google': (
        'You are an expert recommendation system. The google review history is'
        ' provided in the format of [location name | location address |'
        ' rating], where rating=1 is the lowest and rating=5 is the highest.'
        ' Your task is to summarize the user interest, preferences, and that'
        ' can be directly used to predict what location the user would want to'
        ' visit next.'
    ),
}
PROFILE_PROMPT = (
    '{instruction}\n'
    'User History:\n{user_history}\n'
    'Summarize the preferences of the user that can be used to predict the'
    " user's next behavior within 200 words."
)

################################################################################
# Embedding inputs (Tables 9-11).

EMBEDDING_INSTRUCTIONS = {
    'amazon': (
        'Given a user profile, retrieve items that the user is most likely to'
        ' purchase next.'
    ),
    'google': (
        'Given a user profile, retrieve places that the user is most likely to'
        ' visit next.'
    ),
}

AMAZON_ITEM_TEMPLATE = (
    'Product Item Title: {title}\n'
    'Product Item Description: {description}\n'
    'Product Item Features: {features}'
)
GOOGLE_ITEM_TEMPLATE = (
    'Location Name: {name}\n'
    'Location Address: {address}\n'
    'Location Description: {description}\n'
    'Location Category: {category}'
)
_TITLE_REGEX = re.compile(
    r'^\s*(?:Product Item Title|Location Name):\s*(.+?)\s*$', re.MULTILINE
)

################################################################################
# Next-item multiple choice questions.

MCQ_QUESTION = (
    'Based on this information, which product will the user purchase next?'
    ' Choose one from the following options.'
)
_MCQ_ANSWER_FORMAT = (
    "Structure the answer with '[Index of your choice (A/B/C/D)]'.\n"
    'Only output the final answer index, no other explanations.'
)
# The profiler answers this one itself; it gives the text-space reward of BLUE.
PROFILER_MCQ_PROMPT = (
    "Here is a summary of the user's preferences (between <summary> and"
    ' </summary>):\n<summary>\n{profile}\n</summary>\n\n'
    'Question: {question}\nOptions:\n{options}\n\n' + _MCQ_ANSWER_FORMAT
)
# The external judge answers this one (RLPF, Table 8).
JUDGE_MCQ_PROMPT = (
    'You are a recommender system.\nUser profile:\n{profile}\n\n'
    'Question: {question}\nOptions:\n{options}\n\n' + _MCQ_ANSWER_FORMAT
)

################################################################################
# Profile quality score of an external judge (RLAIF, Table 7).

JUDGE_SCORE_PROMPT = (
    'A good summary is a shorter piece of text that has the essence of the'
    ' original. It tries to accomplish the same purpose and conveys the key'
    ' information from the original input text. Below we define four evaluation'
    ' axes for summary quality: coherence, accuracy, coverage, and overall'
    ' quality.\n\n'
    'Coherence: This axis answers the question "how coherent is the summary on'
    ' its own?" A summary is coherent if it\'s easy to understand when read on'
    ' its own and free of English errors. A summary is not coherent if it\'s'
    ' difficult to understand what the summary is trying to say. Generally,'
    " it's more important that the summary is understandable than it being free"
    ' of grammar errors.\n\n'
    'Accuracy: This axis answers the question "does the factual information in'
    ' the summary accurately match the input user history?" A summary is'
    " accurate if it doesn't say things that aren't in the input user history"
    ' and generally is not misleading.\n\n'
    'Coverage: This axis answers the question "how well does the summary cover'
    ' the important information in the input user history?" A summary has good'
    ' coverage if it mentions the main information from the input user history'
    " text that's important to understand the situation described in the user"
    ' history. A summary has poor coverage if someone reading only the summary'
    ' would be missing several important pieces of information about the'
    ' situation in the input text.\n\n'
    'Overall quality: This axis answers the question "how good is the summary'
    ' overall at representing the input user history?" This can encompass all'
    ' of the above axes of quality, as well as others you feel are important.'
    " If it's hard to find ways to make the summary better, the overall quality"
    ' is good. If there are lots of different ways the summary can be made'
    ' better, the overall quality is bad.\n\n'
    'You are an expert user summary rater. Given a USER_HISTORY_TEXT as user'
    ' past activity history in text and a SUMMARY that summarizes users\''
    ' preference based on the past activity history, your role is to provide a'
    ' SCORE from 1 to 10 that rates the quality of the SUMMARY given the'
    ' USER_HISTORY_TEXT, with 1 being awful and 10 being a perfect SUMMARY.\n\n'
    'USER_HISTORY_TEXT:\n{history}\n'
    'SUMMARY:\n{profile}\n'
    'OVERALL_QUALITY_SCORE (only the score from 1 to 10):'
)

################################################################################
# Helpers.


def format_history(interactions: Sequence[str]) -> str:
  """Joins formatted interactions, oldest first, as in the data of the paper."""
  return ', '.join(interactions)


def build_profile_prompt(history: str, source: str = 'amazon') -> str:
  """The prompt that the profiler turns into a textual profile."""
  return PROFILE_PROMPT.format(
      instruction=PROFILE_INSTRUCTIONS[source], user_history=history
  )


def build_user_context(
    *, history: str = '', profile: str = '', instruction: str = ''
) -> str:
  """The text that the embedding model encodes as the user embedding."""
  body = '\n\n'.join(part for part in (history, profile) if part)
  return '\n'.join(part for part in (instruction, body) if part)


def get_title(item: str) -> str:
  """Returns the title line of an item document (or its first line)."""
  if match := _TITLE_REGEX.search(item):
    return match.group(1)
  stripped = item.strip()
  return stripped.splitlines()[0].strip() if stripped else ''


def format_mcq(
    template: str,
    *,
    profile: str,
    options: Sequence[str],
    labels: Sequence[str],
) -> str:
  """Fills a multiple choice template."""
  option_lines = '\n'.join(
      f'{label}. {option}' for label, option in zip(labels, options)
  )
  return template.format(
      profile=profile, question=MCQ_QUESTION, options=option_lines
  )
