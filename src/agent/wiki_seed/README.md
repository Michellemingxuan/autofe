# Idea-engine wiki

What the idea engines know beyond the data. Layout, access and ingest:
`docs/wiki_layout.md` in autofe; the code: `src/agent/wiki.py`, `wiki_ingest.py`.

**Add material in `raw/` only** - markdown or text: knowledge points, case
reviews, notes - each item tagged with where it belongs:

    ---
    source: who or what it comes from
    ---
    ## KB [customer_management/cdss_us_sbs]
    - one knowledge point per bullet
    ## Case CR-30412 [customer_management/cdss_us_sbs]
    the case review

The rest of this folder is kept by the agent: each raw file is folded into the
pages as small deltas - knowledge points (`- [kp-0042] (+2/-1) ...`) added,
updated, merged or removed - and committed (`git log` here shows every change and
why; `log.md` too). The counts are how often features drawn from a point held up
or failed in evaluation. Edits by hand outside `raw/` are kept but recorded as such.

* `domains/<domain>/` - underwriting, customer_management, fraud, marketing: an
  `index.md`, pages true across the domain, and subdomains - one use case each
* `domains/<domain>/<subdomain>/` - `index.md`, subpages, and `cases/` (one page per reviewed
  case, named by its case id - `CR-20931.md`: Key points, Findings, Patterns - and
  `summary.md`: what they teach, without ids). The patterns are the themes open
  explorations draw.
* `cognitive/` - the idea engines, copied from the code
* `experiments/<model>/<run_id>.md` - what each discovery run taught: written when it
  ends, revised after each evaluation of its features
