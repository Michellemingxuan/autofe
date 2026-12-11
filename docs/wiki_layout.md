# Idea-engine wiki: layout

```
 raw materials (developers)              experiment results (evaluations)
   tagged KB points and cases               verdicts, gains, inference
            │                                         │
            ▼                                         ▼
   keeper - ACE-style deltas               reflection - experience extraction
   add / update / merge / remove points     counts on the points behind each
   (ids, dedupe and merge by code)          feature; the run's page; lessons
            │                                         │
            └──────────────►  markdown wiki + git  ◄──┘     one commit per update
                                     │
                                     ▼
              engine-based retrieval: LLM routing + expanded keyword search
                                     │
                                     ▼
                 cognitive engines → ideas (citing points) → features
```

Modules: `agent/wiki.py` (pages, access, search), `agent/points.py` (knowledge
points), `agent/raw_items.py` (raw files), `agent/wiki_ingest.py` and
`agent/tools/wiki_tools/` (the keeper), `agent/experiments.py` (reflection),
`agent/retrieve.py` (retrieval), `agent/wiki_viewer.py` (its pages in the trace
viewer), `agent/wiki_demo.py` (the three flows on a demo wiki, with the model).

```
wiki/                                    its own git repository - kept by the agent, outside autofe's
├── raw/                                 the only folder users touch: drop material here
│   ├── <anything>.md                    hashed, so each version is ingested once
│   └── .ingested.json                   each file's hash, what it became, its commit
│
├── domains/                             four domains, fixed; each has subdomains - one use case each
│   ├── credit_risk/
│   │   ├── index.md                     the domain: overview, links to its subdomains
│   │   ├── <page>.md                    what holds across its subdomains
│   │   └── cdss_us_sbs/                 a subdomain: one use case - a product, a portfolio, a model
│   │       ├── index.md                 the subdomain: overview, links to its pages and cases
│   │       ├── bust_out.md              CBO (credit bust-out); links to fraud
│   │       ├── risk_signals.md          the signals of deterioration, recurring and rare
│   │       ├── reading_signals.md       how to read them: trajectory, timing, convergence
│   │       ├── payment_behaviour.md     how paying changes on the way to default
│   │       └── cases/
│   │           ├── summary.md           what the cases teach together: no ids, names or numbers
│   │           └── <case id>.md         one reviewed case, named by its id: CR-20931.md
│   │
│   ├── underwriting/                    index.md, and subdomains as material arrives
│   ├── fraud/
│   └── marketing/
│
├── cognitive/                           the idea engines - copied from src/agent/wiki_seed/
│   ├── mechanism.md                     (the code owns them; the wiki follows the code)
│   ├── contrastive.md
│   ├── analogy.md
│   ├── morphological.md
│   └── others.md
│
├── experiments/                         what each discovery run taught - written by the harness
│   └── <model>/                         cfg.run.name, e.g. cdss_us_sbs; read by that model alone
│       └── <run_id>.md                  one run: written when it ends, revised after each evaluation
│
├── index.json                           catalog: id, kind, domain (or domain/subdomain), title, summary, links, case_id
└── log.md                               what each ingest changed, and why
```

On first use the wiki is made from `src/agent/wiki_seed/` (the engines, the four
domains' index pages and a README) and committed as "Seed the wiki"; pages
already in the folder are kept, and a seed file the wiki lacks is added later.

The domains are fixed: **underwriting**, **credit_risk**, **fraud** and
**marketing**. The keeper adds subdomains - one per use case, e.g.
`credit_risk/cdss_us_sbs` - each with its index linked from its domain's.
A page directly under a domain holds what is true across its subdomains; cases
are always in a subdomain.
autofe's own repository ignores `wiki/`, so the wiki's pages - which may hold
material from private use cases - never reach it.

A page is markdown with frontmatter: `title` and `summary`. A case page is named
by its case id - the reviewed customer or account, as the material gives it - so
a case has one page in the whole wiki, and `[[CR-20931]]` links it. A pattern
with no case id behind it is a subpage, not a case. Links are `[[id]]`: the path
without `.md`, with or without `domains/`, a domain's or subdomain's name (its
index), or a page name (the linking page's subdomain first, then its domain).

A case page has three sections, in this order:

```markdown
# <title>

## Key points        the case in a few lines: what happened, what the model saw
## Findings          the facts, as reviewed: the behaviour, its timing, the signals
## Patterns          what it shows of the domain, one bullet each:
* **<a short name>** - how it shows, and what would reveal it
```

A Direct Auto-Discovery (a run with no direction and no cases) draws from the
reviewed cases of the use case's subdomain (`agent.wiki.case_domain`). With the
model data: the points of the cases summary (what the cases teach together) and
each case's patterns - and, while those are few, the themes made from the task and
the wiki. With no model data: a case at random, one of its patterns each round.
Either way it reads the page the theme came from. The made themes are also the
form's examples of what a direction can be.

The cases summary is made from the key points and the patterns only, not the
findings.

A run can also be drawn from chosen cases (`params.cases`, or every case of the
subdomain with `params.case_area`) - the run API takes them, though the Discover
form no longer offers them. Its themes are those cases' patterns only, one per
round, and the subdomain's other case pages are held out of it - refused to its
reads, searches, retrieval and brief. The cases summary and the subpages stay open.

The themes made from the task description read the wiki too: the home area's
pages with their points (no ids or counts) and the other domains' pages in a
line each - built on what the wiki knows, and reaching past it.

## Access, per model

Each model has a home - a subdomain; every other subdomain is a cross-domain. Set
in the model's config:

```yaml
agent:
  wiki:
    domain: credit_risk/cdss_us_sbs   # the home: <domain>/<subdomain>
    cross_domain_cases: summary    # summary | open
```

| Page                          | Home        | Cross-domain        |
|-------------------------------|-------------|---------------------|
| domain and subdomain pages    | open        | open                |
| `cases/summary.md`            | open        | open                |
| `cases/<case id>.md`          | open        | closed (an option)  |
| `cognitive/`                  | open        | -                   |
| `experiments/<model>/`        | own model   | -                   |

## Discovery agent's tools

- **Index in the brief:** the titles and one-line summaries of the pages the model may read.
- **`wiki_retrieve(engine, query)`:** engine-based retrieval - see Retrieval below.
- **`wiki_search(query, domain?, kind?)`:** (domain: a domain or a subdomain) ranked word matching over title, summary, case id and body, filtered by access; returns the top pages with snippets.
- **`wiki_read(page)`:** the full page, its case id and its `[[links]]`, capped in size; a closed page returns a short refusal.

## Ingest: the keeper

`src/agent/wiki_ingest.py` runs it; its tools are in `src/agent/tools/wiki_tools/`
(`read.py`, `edit.py`, `versions.py`, bound for the SDK by `for_keeper`). It runs in the background when the server starts and
when a run starts, or by hand: `PYTHONPATH=src python -m agent.wiki_ingest -c <config>`.

Edits made by hand outside `raw/` are committed first, as such, so the history
keeps them. Then, for each raw file not ingested in its current version, the
**keeper** - a model with tools - is given the file, the subdomains, the links not
written yet and the eight pages most like it, and edits the wiki as an editor:

| Tool | What it does |
|---|---|
| `wiki_search`, `wiki_read` | find pages; read one as a file, frontmatter included |
| `add_point`, `update_point`, `merge_points`, `remove_point`, `move_points` | knowledge points as deltas: ids, dedupe and counts are the harness's |
| `create_page` | a page no page covers; a case is named by its case id |
| `add_to_page` | add text after a passage of a page, or at its end |
| `change_in_page` | replace one passage - frontmatter lines too |
| `delete_from_page` | remove one passage |
| `delete_page` | a page shown wrong or redundant; says which pages link to it |
| `move_page` | a page to another id - a case to its subdomain - with the links to it changed |
| `wiki_history` | `git log`, of the wiki or of one page |
| `wiki_diff` | `git show` of a commit, or of one page in it |
| `wiki_restore` | a page as of a commit (a deleted page: as of `<rev>^`) |
| `wiki_revert` | undo the page edits of one commit (raw files and records stay) |
| `finish` | the commit message - refused while a tagged item is not folded in, unless `skipped` says why |

The tools refuse what is not the keeper's: the engines, the cases summaries,
anything outside `domains/`; a passage that is not in the page exactly once; a
page left without its title or body; a case page not named by a case id, or for
a case another subdomain has a page for.

Then the harness updates `cases/summary.md` of each subdomain whose cases changed -
one model call that starts from the page as it is (keeps what holds, adds what the
cases now show, drops what they contradict), with no ids, names or numbers -
rewrites `index.json`, appends the edits to `log.md` and commits it all: **one
commit per raw file**, its message the keeper's. A file that fails leaves no
edits - the pages go back to the last commit - and is recorded with its error,
then tried again once it changes. The same text under another name is skipped.

## Consolidation: cases into topic pages

Cases come in as case pages; a subdomain's topic pages come from what recurs across
them. After an ingest, each subdomain whose cases changed - once it has two or more -
is **consolidated** (`consolidate` in `src/agent/wiki_ingest.py`): the keeper is given
the subdomain's topic pages and its cases' Key points and Patterns, and makes each
pattern seen in two or more cases a point on a topic page - the page its concept
belongs on, or a new one linked from the index - ending "(seen in [[CR-30412]],
[[CR-30977]])". A point the pages have already is sharpened, not repeated; a pattern
of one case stays on its case page. Its tools are the keeper's, allowed the
subdomain's topic pages and index only (`Keeper.only`): the case pages, other
subdomains and undoing a commit are refused. It commits once, when it changed
anything - a failure leaves no edits - and the trace viewer lists it as a
Consolidation. To run it by hand, for cases already in the wiki:

```bash
PYTHONPATH=src python -m agent.wiki_ingest -c <config> --consolidate credit_risk/pot_us_sbs
PYTHONPATH=src python -m agent.wiki_ingest -c <config> --consolidate      # every subdomain with cases
```

## Experiments

A page per discovery run, `experiments/<model>/<run_id>.md`, by `src/agent/experiments.py`:

- **When the run ends**, the page is written: the facts from the run's own files
  (direction or the themes drawn, what was screened, the features kept with their
  screen gains) and the model's reflection on them and on the run's `process.md`.
- **When an evaluation ends** - with the inference on the target cases - the page
  of each run whose features it measured is revised: the evaluation's facts go in
  (each feature's and combination's verdict, test Gini gain, capture gain, SHAP
  rank, and how many target cases the new model flags sooner than base, or alone),
  and the reflection is revised in their light; the evaluation outweighs the screen.

```markdown
## Run              facts: the direction, the themes, the features kept
## What helped      the reflection
## What did not
## Why
## Evaluation       facts: one subsection per evaluation, ### Evaluation <eval_id>
## Next             what a later run should try, or stop trying
```

Only the model's own runs read its pages; the discovery agent sees them in its
brief. Each write is one commit of the wiki; the server writes them in the
background, and an ingest and a page write never run at once.

## Knowledge points

Knowledge is kept as points - one bullet each, as ACE keeps its playbook:

```markdown
- [kp-0042] (+2/-1) **Revolving pay-rate collapse** - a sudden, severe fall in the
  revolving payment rate: a cliff, not a slope.
```

The id is the harness's; the counts are how often a feature drawn from the point
held up (+) or failed (-) in evaluation, and show once there are any. Points live
on subpages, in a case's Key points and Patterns (its Findings are facts) and on
`experiments/<model>/lessons`; index pages are navigation and hold none.

Updates are deltas merged by code: `add_point` (refused, with the twin's id, when
a point of the same area says it already - grow-and-refine), `update_point` (same
id and counts), `merge_points` (counts summed), `remove_point`, `move_points`
(to another page, id and counts kept; refused beside a point that says it). A
passage edit that would change a point, or add a bullet as text, is refused.

As the wiki grows, the keeper keeps it searchable by words: one name per concept,
its other names on the point ("**Chronic underpayment** (also: low paydown) -
...") or in a page's first line, never a second point under another name; and a
page past 30 points or 8,000 characters - `wiki_read` and `add_point` say so - is
split by concept into subpages, its points moved with `move_points`.

## Raw materials

Developers drop files in `raw/`; each item is tagged with where it belongs:

```markdown
---
source: collections team, case reviews Q3
---
## KB [credit_risk/cdss_us_sbs]
- one knowledge point per bullet
## KB [fraud, credit_risk/cdss_us_sbs]
- a point that bears on both
## Case CR-30412 [credit_risk/cdss_us_sbs]
the case review
```

The keeper is told each item and its tags, and `finish` is refused while a
tagged item has no edit in its tagged area and no reason in `skipped`. Untagged
text is filed where it fits.

## Reflection: experiment results into the wiki

Ideas cite the points they draw on (`sources`). When an evaluation ends:

1. **Counts** - each feature's verdict follows its idea to the points it cites:
   PASS adds one helpful, FAIL one harmful - once per evaluation and feature
   (`experiments/<model>/feedback.json`).
2. **The run's page** is revised with the evaluation's facts (see Experiments).
3. **Lessons** - the reflection gives lessons deltas (add, update, remove) for
   `experiments/<model>/lessons`, merged by code like the keeper's: a lesson like
   one there already is left out.

## Retrieval: query → route → hits → ideas

`wiki_retrieve(engine, query)`, a discovery tool:

| Engine | Its reach |
|---|---|
| mechanism | in-domain: the home subdomain, its domain's own pages, the lessons |
| contrastive | the home subdomain's cases, the lessons |
| analogy | cross-domain: every other domain and subdomain, their cases' summaries |
| morphological | the lessons, the home subdomain |
| others | everything the model may read |

A model call routes the query within the reach - the areas (with why) and the
words the wiki would use for it - and a keyword search (BM25) ranks the points
and paragraphs there, the expansions at 0.6 of a query word, a point's counts
moving it up or down. A failed routing searches the whole reach with the query's
own words. Each retrieval is a `wiki_retrieved` event of the run.

## Seeing it: the viewer

The viewer (`http://127.0.0.1:49020`, beside the server) has a navigation panel on
the left: **Trace** (`/trace`, the model calls, run by run) and **Wiki**:

- **Update records** (`/wiki`) - one row per update of the wiki: its commit, status
  (Committed, Run write-up, Evaluation, Manual Edit, Skipped, Failed, Seed), the raw
  file or source, the pages it touched, when; Details opens the message and the
  files, and links to the update.
- **An update** (`/wiki/commit/<rev>`) - a figure: the raw material on the left,
  item by item with its tags (`KB_POINT · cards`, `CASE · C-9001`); a card per wiki
  page it changed on the right (Modified, Merged, Created, Auto-Regenerated), with
  its +/− counts and its diff, scrolling; a line from each item to each page, labelled with the keeper's
  operation (`+ add_point`, `⇄ merge_points`, `+ create_page`), and a dashed one
  from a case to the cases summary made again from it. For an evaluation: each
  feature, PASS or FAIL, to the points it cited (`+1 helpful`, `+1 harmful`), the
  reflection to the run's page and the lessons. Each line is
  the keeper's own record: every edit it makes names the raw item it folds in
  (`item=3`, 0 for a link or tidying of its own), and an edit made for one item
  does not count for another when finish checks the tags. Updates ingested before
  edits were named this way have their links read from the items' tags and words,
  and say so.
- **Ideation** (`/wiki/ideate`) - an engine, a home area and a query, through the
  four steps an idea takes: the engine's reach in the wiki; the model's routing
  (areas, with why, and the widened words); the keyword search's hits, with their
  counts and scores; the model reasoning through the engine's move to ideas, each
  citing the points it stands on. It calls the configured model.

A run's retrievals are in its Model calls, as its `wiki_retrieve` tool calls and
their results. The flows are tested in `tests/test_wiki_flows.py`; to watch them
with the model on a demo wiki (made-up material, never yours):

    PYTHONPATH=src python -m agent.wiki_demo -c configs/synthetic_agent.yaml
    # -> http://127.0.0.1:49021/wiki
