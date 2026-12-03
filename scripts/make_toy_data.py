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
"""Generates the synthetic users in examples/toy, which show the data format.

python scripts/make_toy_data.py
"""

import json
import pathlib
import random


ITEMS = {
    'coffee': [
        'Pour-over Dripper', 'Burr Grinder', 'Gooseneck Kettle',
        'Espresso Tamper', 'Cold Brew Jar', 'Milk Frother', 'Coffee Scale',
        'Paper Filters',
    ],
    'running': [
        'Trail Shoes', 'Running Belt', 'Reflective Vest', 'Merino Socks',
        'Hydration Pack', 'Foam Roller', 'Head Torch', 'Compression Sleeves',
    ],
    'desk': [
        'Standing Desk', 'Monitor Arm', 'Mechanical Keyboard', 'Desk Mat',
        'Cable Tray', 'Task Lamp', 'Laptop Stand', 'Wrist Rest',
    ],
    'garden': [
        'Pruning Shears', 'Seed Starter Tray', 'Watering Can', 'Herb Planter',
        'Compost Bin', 'Garden Gloves', 'Plant Labels', 'Soil Meter',
    ],
}
OUTPUT_DIR = pathlib.Path(__file__).resolve().parent.parent / 'examples' / 'toy'


def make_users(
    num_users: int, prefix: str, ids: dict[str, str], rng: random.Random
) -> list[dict[str, object]]:
  """Each user likes one category, and buys one more item of it."""
  users = []
  for i in range(num_users):
    category = rng.choice(list(ITEMS))
    liked = rng.sample(ITEMS[category], 6)
    others = [t for c, ts in ITEMS.items() if c != category for t in ts]
    history = [(title, rng.choice([4, 5])) for title in liked[:5]]
    history += [(title, rng.choice([1, 2])) for title in rng.sample(others, 2)]
    rng.shuffle(history)
    users.append(dict(
        uid=f'{prefix}-{i}',
        history=[f'[{title} | {rating:.1f}]' for title, rating in history],
        positive=ids[liked[5]],
        negative=[ids[title] for title in rng.sample(others, 9)],
    ))
  return users


def main() -> None:
  rng = random.Random(0)
  titles = [(c, t) for c, ts in ITEMS.items() for t in ts]
  ids = {title: f'item{i:03d}' for i, (_, title) in enumerate(titles)}
  id2doc = {
      ids[title]: (
          f'Product Item Title: {title}\n'
          f'Product Item Description: {title} for your {category} setup.\n'
          'Product Item Features: durable, easy to clean'
      )
      for category, title in titles
  }
  OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
  for name, content in dict(
      id2doc=id2doc,
      train=make_users(32, 'train', ids, rng),
      test=make_users(8, 'test', ids, rng),
  ).items():
    text = json.dumps(content, indent=1) + '\n'
    (OUTPUT_DIR / f'{name}.json').write_text(text)


if __name__ == '__main__':
  main()
