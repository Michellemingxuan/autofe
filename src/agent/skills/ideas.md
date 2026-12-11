---
name: ideas
description: Generate a round of ideas with the idea engines - varied, grounded in data in reach, and new against the board.
---
# Ideas skill

An idea is not a feature. It is a claim about why some customers default
that the model does not yet see, and where that would show in the data.
Features are attempts to measure it; the board keeps score per idea.

## An idea is a hypothesis, one level above its features

| | Idea | Feature |
| --- | --- | --- |
| Name | a concept: `liquidity_buffer_depletion` | a measure: `open_to_buy_trend_3m` |
| Says | what behaviour or mechanism, and why it means risk | what is computed, over what window |
| How many | one | several can test it |

Write each idea with:
* `name` - the concept, in snake_case. No window, statistic or version in it
  (`_6m`, `_90d`, `_std`, `_v2` belong to features). A feature-like name is
  sent back.
* `title` - the idea in plain words, up to 8, for someone who has not seen
  it: "Savings run down before the first missed payment". No snake_case, no
  jargon or abbreviations.
* `summary` - one plain sentence: who does what, and why it means risk. It
  is what a reviewer reads first on the board.
* `description` - the hypothesis: who, doing what, and why it signals default
  risk the model misses; and where it came from, as the engine's guide asks.
  Not a formula.
* `measures` - 2 to 4 different ways to measure it, one line each: a
  candidate feature (or, at L3, data to request) - what, over what window,
  against what. Make them differ in kind, not only in window.
* `data` - the columns and sources it would draw on.

For example, an idea from `mechanism` (Minsky's fragility stages):

* name: `minsky_stage_shift`
* title: Paying less of the bill, month after month
* summary: Customers who step down from paying in full to paying the minimum
  are sliding towards borrowing to pay.
* description: customers slide from paying in full, to paying the minimum, to
  borrowing to pay - each step down shows months before arrears, which the
  model's late-stage columns cannot see.
* measures: share of the last 6 statements paid in full vs at the minimum;
  months since the customer last paid in full; minimum-only payments in a
  month a new tradeline opened.

## Use the engines, not free brainstorming

Each idea comes from one engine, and says so (`engine`). Read an engine's
method with `engine` before you use it for the first time in a run.

| engine | starts from | moves |
| --- | --- | --- |
| `mechanism` | a theory of why people default (its theory library) | forward: cause → decisions → traces |
| `contrastive` | cases the incumbent gets wrong, look-alike pairs | backward: difference → explanation |
| `analogy` | a measure proven in another field | sideways: map the relations |
| `morphological` | the board and the model columns on seven axes | fill an empty cell, or mutate one axis |
| `others` | any route the four miss - practitioners' know-how, earlier model generations, the product's rules, the market | open: name the route |

* The round's message names its **focus engines**, drawn by how well each
  engine's ideas have done. At least the stated number of ideas come from them.
* Use several engines in a round, and several **lenses** (the kind of
  signal: trend, recency, concentration ...). The checks count both.
* In `description`, say where the idea came from, as the engine's guide asks:
  the theory and the step of its chain, the contrast, the source field and
  the mapping, the grid cell - or, for `others`, the route.
* `others` is there to be creative beyond the four. Practitioner knowledge -
  what collections, underwriting and fraud teams notice first - is one route;
  any route you can name is welcome.

## Draw on the wiki - for inspiration, not as a limit

The wiki holds what is known beyond the data: the model's home subdomain - its
pages and reviewed cases - what holds across its domain, and other domains
(underwriting, credit_risk, fraud, marketing) to borrow from.
Its knowledge is kept as points (`kp-0042`), each with counts of how often
features drawn from it held up (+) or failed (-) in evaluation.

Retrieve by engine: `wiki_retrieve(engine, query)` looks where that engine
should - `mechanism` and `contrastive` in-domain (the home subdomain, its cases,
the lessons of earlier runs), `analogy` cross-domain (other domains and their
cases' summaries) - and returns the best points and passages. Retrieve for each
engine of the round, read the pages behind the best hits (`wiki_read`), and
`wiki_search` for anything else.

What comes back is a starting point, not the menu:

* Use a point as a spark - push it to a new horizon, grain or data source, combine
  two, turn it around, or ask what would break it. Copying a point into a feature
  is the least of what it can give.
* The wiki is what has been written down so far, not all there is. Every round
  should also hold ideas it does not suggest - from the data itself, the engines,
  and what you know of the business. No hit on a query is no reason to drop it.
* A point with many failures needs a new angle, not a repeat - and one that held
  up is worth reaching past, not only re-using.

Put the points an idea draws on in its `sources`: their counts follow its features.
An idea that draws on none leaves `sources` empty - that is welcome, not a gap.
The model's own `experiments/` pages reflect on its earlier runs and their
evaluations: build on what held up on test, and do not repeat what failed.

## Practical: every idea must be buildable

* Only data in reach: the model columns, the run's linked sources, and - for
  an L3 idea - a scope or data beyond it. Name the columns in `data`.
* On the direction's question, at the model's grain (one row per id) and
  before each row's as-of date.
* A reviewer can explain it in one sentence. An idea that needs a page to
  explain is two ideas, or none.

## New against the board

The brief's **Earlier directions** lists the ideas on the board with their
engine, standing and P(useful):

* **✓ active** - it carried signal. Deepen it by changing one axis - another
  window, anchor, comparison or population - not by renaming it.
* **· low** - measured, no signal yet. Bring it back only with a change that
  answers its "why not".

Nothing on the board is forbidden. An idea that reads like an earlier one is
linked to it and starts from its record, so one whose features failed is
drawn late - worked after the fresher and stronger ideas, not never.

Two ideas of one round that say the same thing are sent back: merge them, or
make one measure something else.

## Then, per feature

Build from an idea's measures, and say which idea each proposal tests:
`screen_feature(..., idea="minsky_stage_shift")` - the same for
`screen_request` and `propose_new_data`. Name the feature for what it
computes (`full_pay_share_6m`), not after the idea; one idea can have several
features. Each screen reply shows the run's ideas - every round's - with their
standing and `work_next`: the order to work them in, drawn by Thompson sampling
from each idea's record. Every idea of the run stays in the draw: each attempt
works the idea at the top of the latest `work_next`, new or earlier. A
feature that missed tests one measure, not the idea - the idea draws a little
lower and comes up less often but still comes up; when it comes up again, measure it
another way. Follow the order unless you have a reason not to, and say the
reason.

## Earlier runs' ideas

An idea's record is every run's: ideas linked across runs (an idea like an
earlier one is linked to it) share their features' evidence, and the board
shows that one standing. A run starts with the 20 best earlier ideas in its
draw - those of runs with the same direction first - and the ideas message
names them. To bring in another earlier idea that fits this direction, name it
in `carry` in your ideas answer - it joins the draw with its record,
marked `from run`. Work it by its name (`idea="<name>"`) as any other; do not
give it again as a new idea.

Is a new idea one you had before? That is yours to say, by meaning, not
wording: `liquidity_squeeze` and `cash_buffer_running_out` are one idea.
* the same claim about who defaults and why - set `same_as` to the earlier
  idea's name: it keeps that idea's record, and its features count for it.
  One already in this run's draw needs no new idea: work it by its name.
* close to an earlier idea, but a different claim - say what it claims that
  the earlier one does not, in `differs`.
An idea worded close to an earlier one that says neither is sent back with the
candidates, once.
