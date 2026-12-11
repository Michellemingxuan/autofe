import { useEffect, useState } from 'react'
import { api, rerunDraft, usePolled, type RerunDraft } from '../api'
import { navigate } from '../App'
import type { Level, Params, RunSummary, ScreenMetricChoice, Workspace } from '../types'
import { SOURCE_STATE } from './Rail'
import { modeOf } from '../mode'
import s from './NewDirection.module.css'
import { isRate } from '../format'

type Props = {
  workspace: Workspace | null
  runs: RunSummary[]
  initialDirection: string | null
  busy: string | null          // why a run cannot start now: it is queued instead
  onStarted: (runId: string) => void
  onQueued: () => void
}

const EXAMPLES = [
  'Use payment behaviour relative to spending to find risk the bureau columns miss.',
  'Look for early signs of cash-flow stress in the recent balance trajectory.',
  'Are there CAS authorization variables the model does not use that signal distress?',
]

const LEVELS: { level: Level; title: string; text: string }[] = [
  { level: 'L1', title: 'L1 · model dataset', text: 'Features from the model dataset\'s own columns' },
  { level: 'L2', title: 'L2 · additional data', text: 'Features that use the additional data - aggregated first, alone or with model columns' },
  { level: 'L3', title: 'L3 · request data', text: 'SQL for data the model lacks. Alone: a data-request run, nothing screened' },
]

// Two directions are the same when only case, spacing or a closing stop differ.
const sameText = (x: string) => x.toLowerCase().replace(/[\s.!?。]+$/, '').replace(/\s+/g, ' ').trim()
const when = (ts: number) => new Date(ts * 1000).toLocaleString([], {
  month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false,
})

/** Start a direction: the idea in words, and the run's parameters. */
export function NewDirection({ workspace, runs, initialDirection, busy, onStarted, onQueued }: Props) {
  const [direction, setDirection] = useState(initialDirection ?? '')
  const [themePool] = usePolled(api.themes, [], 5000)
  const [params, setParams] = useState<Params | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [starting, setStarting] = useState(false)
  const [queued, setQueued] = useState<number | null>(null)   // its place in line, once queued
  // A direction run before: asked about once per wording - on arrival, or on Start.
  const [asking, setAsking] = useState(false)
  const [answered, setAnswered] = useState<string | null>(null)
  const [arrived, setArrived] = useState(false)      // asked on arriving by a link, not on Start
  // "Edit & re-run" lands here with the earlier run's direction and settings.
  const [rerun] = useState<RerunDraft | null>(() => {
    const draft = rerunDraft.take()
    return initialDirection === null ? draft : null
  })
  // Direct Auto-Discovery: no direction, no cases - each round draws its own theme.
  const [auto, setAuto] = useState(() =>
    !!rerun && !rerun.direction.trim() && !rerun.params.cases?.length && !rerun.params.case_area)
  useEffect(() => {
    // An area's run re-runs on the area's cases as they are now.
    if (rerun) { setDirection(rerun.direction); setParams({ ...rerun.params, cases: null, case_area: null }) }
  }, [rerun])

  // Defaults arrive with the workspace (the config file's agent section);
  // sources default to the ones whose linkage is confirmed.
  useEffect(() => {
    if (workspace && !params && !rerun) {
      setParams({ ...workspace.defaults,
                  sources: workspace.sources.filter((x) => x.state === 'linked').map((x) => x.name) })
    }
  }, [workspace, params])

  // L3 alone writes SQL; anything else builds features in pandas or spark.
  useEffect(() => {
    if (!params || !workspace) return
    const only = params.levels.length === 1 && params.levels[0] === 'L3'
    if (only && params.engine !== 'sql') setParams({ ...params, engine: 'sql' })
    if (!only && params.engine === 'sql') setParams({ ...params, engine: workspace.defaults.engine })
  }, [params?.levels.join(',')])  // eslint-disable-line

  // The latest earlier run of the same direction - not when re-running it on purpose.
  const earlier = !rerun && direction.trim()
    ? runs.find((r) => !r.explore && sameText(r.direction) === sameText(direction)) ?? null
    : null
  const unanswered = !!earlier && !auto && answered !== sameText(direction)
  // Arriving with a direction (a link) that was run before: ask straight away.
  useEffect(() => {
    if (initialDirection && unanswered) { setArrived(true); setAsking(true) }
  }, [initialDirection, !!earlier])  // eslint-disable-line

  if (!workspace || !params) return <div className={s.wrap}>Loading…</div>
  const pool = themePool?.themes ?? []
  const mode = modeOf(workspace)                   // what the use case's mode changes here
  const open = auto                              // an auto-discovery: themes drawn from the pool
  const empty = !auto && !direction.trim()     // guided, with nothing to guide it
  // The made themes show what a direction can be; until they are made, a few written ones.
  const examples = themePool?.examples?.length ? themePool.examples.slice(0, 4) : EXAMPLES
  const set = <K extends keyof Params>(key: K, value: Params[K]) => setParams({ ...params, [key]: value })
  const toggle = <T,>(list: T[], item: T) =>
    list.includes(item) ? list.filter((x) => x !== item) : [...list, item]

  const start = async (anyway = false) => {
    if (!anyway && unanswered) { setArrived(false); setAsking(true); return }
    setError(null)
    setQueued(null)
    setStarting(true)
    try {
      const reply = await api.start(auto ? '' : direction.trim(),
                                    { ...params, cases: null, case_area: null },
                                    rerun?.replaces, !!busy)
      if (reply.run_id) onStarted(reply.run_id)
      else {
        setQueued(reply.position ?? null)
        onQueued()
      }
    } catch (e: any) {
      setError(e.message)
    } finally {
      setStarting(false)
    }
  }

  // L3 alone is a data-request run: nothing is screened; the agent proposes SQL.
  const l3Only = params.levels.length === 1 && params.levels[0] === 'L3'
  const noFeatureLevel = params.levels.length === 0
  const needsSource = params.levels.includes('L2') && !params.sources.length

  return (
    <div className={s.wrap}>
      <header className={s.header}>
        <span className={`eyebrow ${s.eyebrow}`}>Step 2 · Discover</span>
        <h1 className={s.title}>{rerun ? 'Re-run a direction' : 'New direction'}</h1>
        {rerun && (
          <p className={s.rerunNote}>
            Starting replaces the earlier run: its features and requests leave the pool, and the
            run is kept on disk under <code>replaced/</code>.
          </p>
        )}
      </header>

      <div className={s.grid}>
        <section className={s.card}>
          <div className={s.dirHead}>
            <div className={s.dirIntro}>
              <div className={`eyebrow ${s.cardHead}`}>Direction</div>
              <p className={s.lead}>
                {mode.screened
                  ? 'Describe how you think the model could be improved. The agent explores the data, writes features at the levels you allow, and screens each one against base.'
                  : 'Describe what tells the cases apart. The agent explores the cases and their tables, and writes features at the levels you allow - each verified once it runs on the cases.'}
              </p>
            </div>
            <div className={s.modeSwitch} role="tablist">
              <button role="tab" aria-selected={!auto} className={!auto ? s.modeOn : ''}
                      onClick={() => setAuto(false)}>Guided Discovery</button>
              <button role="tab" aria-selected={auto} className={auto ? s.modeOn : ''}
                      onClick={() => setAuto(true)}>Direct Auto-Discovery</button>
            </div>
          </div>
          <div className={`${s.guided} ${auto ? s.paused : ''}`}>
            <div className={s.guidedInputs} aria-disabled={auto}>
              <div className={`${s.panel} ${s.panelMain}`}>
                <div className={s.panelHead}>
                  <span className={s.bolt} aria-hidden="true">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2"
                         strokeLinecap="round" strokeLinejoin="round"><path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z" /></svg>
                  </span>
                  <span className={s.panelTitle}>Direction</span>
                </div>
                <textarea className={s.text} rows={4} value={direction} disabled={auto}
                          placeholder="e.g. customers who pay back less of what they spend are riskier"
                          onChange={(e) => setDirection(e.target.value)} />
                <div className={s.examples}>
                  <span className={s.examplesLabel}>Try one:</span>
                  {examples.map((x) => (
                    <button key={x} className={s.example} disabled={auto} onClick={() => setDirection(x)}>{x}</button>
                  ))}
                </div>
                {earlier && (
                  <div className={s.seen}>
                    You explored this direction on {when(earlier.started)} ({earlier.mode === 'l3'
                      ? `${earlier.requests} data request${earlier.requests === 1 ? '' : 's'}`
                      : `${earlier.verified} verified`}).
                    <button className={s.seenLink} onClick={() => navigate('discover', earlier.run_id)}>Open that run ›</button>
                  </div>
                )}
              </div>
            </div>
            {auto && (
              <div className={s.pausedPill}>
                <span className={s.pausedDot} />Auto-discovery active — inputs paused
                <button onClick={() => setAuto(false)}>Resume</button>
              </div>
            )}
          </div>
          {auto && (
            <div className={s.autoNote}>
              {mode.screened
                ? <>Each round draws one of <b>{pool.length}</b> directions: what the reviewed cases
                    of <b>{workspace.case_domain ?? 'the subdomain'}</b> teach together and the patterns
                    they show{pool.some((x) => !x.case && !x.page) ? ' - with directions made from the task, as the cases are few' : ''}.</>
                : <>Each round picks a reviewed case of <b>{workspace.case_domain ?? 'the subdomain'}</b> at
                    random and takes one of its patterns as the direction - {pool.length} pattern{pool.length === 1 ? '' : 's'} in all.</>}
              {!pool.length && (mode.screened ? ' None yet - make the themes in Setup.'
                : ' None yet - add reviewed cases with patterns to the wiki.')}
            </div>
          )}
          <div className={s.context}>
            <span><b>{workspace.base_features}</b> base features</span>
            {mode.screened
              ? <span><b>{workspace.screen_rows.fit.toLocaleString()}</b> rows fit ·
                  <b> {workspace.screen_rows.scored.toLocaleString()}</b> scored</span>
              : <span><b>{workspace.screen_rows.fit.toLocaleString()}</b> case rows</span>}
            <span title={workspace.id_format}>id <code>{workspace.id_column}</code></span>
          </div>
        </section>

        <section className={s.card}>
          <div className={`eyebrow ${s.cardHead}`}>Parameters
            <span className={s.prefill}> · prefilled from the config file</span></div>

          <div className={s.row2}>
            <Field label={l3Only ? 'K kept requests' : 'K verified features'}
                   hint={(l3Only ? 'Data requests the challenge keeps' : 'Verified features the agent aims for')
                     + ' - failed attempts do not count; it may make up to 3 × K attempts'}>
              <input type="number" min={1} max={500} value={params.K}
                     onChange={(e) => set('K', Math.max(1, Number(e.target.value) || 1))} />
            </Field>
            <Field label="Model">
              <select value={params.model} onChange={(e) => set('model', e.target.value)}>
                {workspace.choices.models.map((m) => <option key={m}>{m}</option>)}
              </select>
            </Field>
          </div>

          <div className={s.row2}>
            <Field label="Ideas per round"
                   hint="Ideas the agent gives at a time; when a round's ideas are used and the target is not reached, it gives the next round, knowing what worked">
              <input type="number" min={3} max={50} value={params.ideas_per_round ?? 10}
                     onChange={(e) => set('ideas_per_round', Math.max(3, Number(e.target.value) || 3))} />
            </Field>
            {!l3Only ? (
              <Field label="Feature complexity"
                     hint="The most complex a feature may be, counted from its code; one above it is refused before it runs">
                <div className={s.segment}>
                  {(workspace.choices.complexity ?? []).map((c) => (
                    <button key={c.level} title={c.limits}
                            className={(params.max_complexity ?? 'complex') === c.level ? s.segOn : undefined}
                            onClick={() => set('max_complexity', c.level)}>
                      {c.level === 'simple' ? 'Simple' : c.level === 'moderate' ? 'Up to moderate' : 'Any'}
                    </button>
                  ))}
                </div>
              </Field>
            ) : <div />}
          </div>

          {/* The mode (src/mode.ts): with no model data nothing is screened. */}
          {!l3Only && mode.screened && (
            <Field label="Screening metrics"
                   hint="A feature is verified when it gains more than the minimum on each metric ticked - for an error, a fall">
              <ScreenMetrics choices={workspace.choices.screen_metrics ?? []}
                             value={params.screen_metrics ?? legacyGates(params)}
                             onChange={(v) => set('screen_metrics', v)} />
            </Field>
          )}

          <Field label="Levels">
            <div className={s.levels}>
              {LEVELS.map((l) => (
                <label key={l.level} className={`${s.level} ${params.levels.includes(l.level) ? s.levelOn : ''}`}>
                  <input type="checkbox" checked={params.levels.includes(l.level)}
                         onChange={() => set('levels', toggle(params.levels, l.level))} />
                  <span className={s.levelText} title={l.text}>
                    <span className={s.levelTitle}>{l.level} · {mode.levels[l.level] ?? l.title}</span>
                  </span>
                </label>
              ))}
            </div>
          </Field>

          <Field label="Engine" hint={l3Only
            ? 'A data-request run writes BigQuery SQL; its local checks run in ' + workspace.defaults.engine
            : 'What the agent writes its feature code in'}>
            <div className={s.segment}>
              {workspace.choices.engines.map((eng) => {
                const allowed = l3Only ? eng === 'sql' : eng !== 'sql'
                return (
                  <button key={eng} disabled={!allowed} className={params.engine === eng ? s.segOn : ''}
                          title={allowed ? undefined : eng === 'sql' ? 'Only for L3 alone' : 'Not for a data-request run'}
                          onClick={() => set('engine', eng)}>{eng}</button>
                )
              })}
            </div>
          </Field>

          <Field label="Sources">
            <div className={s.sources}>
              {workspace.sources.length === 0 && <span className={s.hint}>No additional data</span>}
              {workspace.sources.map((src) => (
                <label key={src.name} className={s.source} title={SOURCE_STATE[src.state].hint}>
                  <input type="checkbox" checked={params.sources.includes(src.name)}
                         onChange={() => set('sources', toggle(params.sources, src.name))} />
                  <span className={s.sourceName}>{src.name}</span>
                  <span className={`${s.badge} ${s[src.state]}`}>{SOURCE_STATE[src.state].label}</span>
                </label>
              ))}
            </div>
          </Field>

          {params.sources.some((n) => workspace.sources.find((x) => x.name === n)?.state === 'needs_linkage') && (
            <div className={s.note}>
              Some ticked sources have no confirmed linkage yet - confirm them in Setup first, or
              the agent will propose one mid-run for you to approve.
            </div>
          )}
          {noFeatureLevel && <div className={s.warn}>Tick at least one level.</div>}
          {params.levels.length > 1 && (() => {
            const linked = params.sources.some((n) => workspace.sources.find((x) => x.name === n)?.state === 'linked')
            const order = ['L2', 'L1', 'L3'].filter((lv) => params.levels.includes(lv as Level) && (lv !== 'L2' || linked))
            const w = (workspace.defaults.level_weights ?? [0.5, 0.3, 0.2]).slice(0, order.length)
            const total = w.reduce((a, b) => a + b, 0)
            return order.length > 1 ? (
              <div className={s.note}>
                The target of {params.K} results is split across levels at random, each drawn with{' '}
                {order.map((lv, i) => `${lv} ${Math.round((w[i] / total) * 100)}%`).join(' · ')}
                {params.levels.includes('L2') && !linked ? ' - L2 is left out: no linked source is ticked' : ''}.
              </div>
            ) : null
          })()}
          {l3Only && (
            <div className={s.note}>
              <b>Data-request run.</b> Nothing is built or screened. The agent reads the scopes
              ({Object.keys(workspace?.scopes ?? {}).join(', ') || 'none set up'}) and your notes, then
              proposes data requests until {params.K} survive its challenge - within a scope as SQL,
              beyond scope as an idea and the data it needs - for you to review and download when it
              ends.
            </div>
          )}
          {needsSource && <div className={s.warn}>L2 needs at least one source.</div>}
          {error && <div className={s.error}>{error}</div>}

          <div className={s.startRow}>
            <button className={s.start} disabled={(open && !pool.length) || empty || starting || noFeatureLevel}
                    title={open && !pool.length ? 'Auto-discovery needs themes to draw'
                      : empty ? 'Write a direction - or switch to Direct Auto-Discovery' : undefined}
                    onClick={() => start()}>
              {starting ? 'Starting…'
                : busy ? 'Add to the queue'
                : rerun ? 'Re-run, replacing the earlier run'
                : open ? 'Start auto-discovery'
                : l3Only ? 'Start data-request run' : 'Start direction'}
            </button>
            {rerun && (
              // Nothing has changed yet: back to the earlier run, as it was.
              <button className={s.cancel} disabled={starting}
                      onClick={() => navigate('discover', rerun.replaces)}>Cancel</button>
            )}
          </div>
          {queued !== null && (
            <div className={s.queued}>
              Queued{queued ? ` - ${ordinal(queued)} in line` : ''}. It starts on its own when a run ends;
              add another direction, or follow the line in the rail.
            </div>
          )}
          {busy && queued === null && (
            <p className={s.hint}>{busy} - this one waits in the queue and starts when one ends.</p>
          )}
        </section>
      </div>
      {asking && earlier && (
        <div className={s.backdrop} onClick={() => setAsking(false)}>
          <div className={s.dialog} role="dialog" aria-modal="true" aria-labelledby="seen-title"
               onClick={(e) => e.stopPropagation()}>
            <h2 id="seen-title" className={s.dialogTitle}>You have explored this direction before</h2>
            <p className={s.dialogText}>“{earlier.direction}”</p>
            <p className={s.dialogMeta}>
              Run {when(earlier.started)} · {earlier.status === 'running' ? 'still running'
                : earlier.status === 'done' ? 'finished' : 'unfinished'} · {earlier.mode === 'l3'
                ? `${earlier.requests} data request${earlier.requests === 1 ? '' : 's'} kept`
                : `${earlier.verified} feature${earlier.verified === 1 ? '' : 's'} verified`}
            </p>
            <p className={s.dialogText}>Would you like to open that run, or start a fresh one?</p>
            <div className={s.dialogActions}>
              <button className={s.cancel} onClick={() => setAsking(false)}>Edit the direction</button>
              <button className={s.cancel} onClick={() => {
                setAnswered(sameText(direction))
                setAsking(false)
                if (!arrived) void start(true)
              }}>{arrived ? 'Set up a new run' : 'Start a new run'}</button>
              <button className={s.start} autoFocus onClick={() => navigate('discover', earlier.run_id)}>
                Open the earlier run</button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

const ordinal = (n: number) => `${n}${n % 10 === 1 && n % 100 !== 11 ? 'st'
  : n % 10 === 2 && n % 100 !== 12 ? 'nd' : n % 10 === 3 && n % 100 !== 13 ? 'rd' : 'th'}`

function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <div className={s.field}>
      <div className={s.fieldLabel} title={hint}>{label}</div>
      {children}
    </div>
  )
}

/** The gates of a run from before it chose its metrics: Gini, and capture if set. */
const legacyGates = (p: Params): Record<string, number> => ({
  adj_gini: p.min_gini_gain ?? 0,
  ...(p.min_capture_gain != null ? { capture: p.min_capture_gain } : {}),
})

/** The metrics a feature is screened on - any registered one of the model's task -
 *  each with the gain it must clear. */
function ScreenMetrics({ choices, value, onChange }: {
  choices: ScreenMetricChoice[]; value: Record<string, number>; onChange: (v: Record<string, number>) => void
}) {
  const flip = (name: string) => {
    const next = { ...value }
    if (name in next) delete next[name]
    else next[name] = 0
    if (Object.keys(next).length) onChange(next)
  }
  return (
    <div className={s.metrics}>
      <div className={s.metricChips}>
        {choices.map((c) => (
          <label key={c.name} className={`${s.metricChip} ${c.name in value ? s.metricOn : ''}`}
                 title={[c.help, c.source !== 'built-in' ? `from ${c.source}` : ''].filter(Boolean).join(' · ')}>
            <input type="checkbox" checked={c.name in value} onChange={() => flip(c.name)} />
            {c.label}<span className={s.metricWay}>{c.higher_is_better ? '↑' : '↓'}</span>
          </label>
        ))}
      </div>
      {choices.filter((c) => c.name in value).map((c) => (
        <div key={c.name} className={s.metricGate}>
          <span>{c.label} {c.higher_is_better ? 'gain' : 'fall'} above</span>
          {/* A rate's gate in percentage points, as its gains read; kept as a fraction. */}
          {isRate(c.name)
            ? <><input type="number" step={0.1} value={+(value[c.name] * 100).toFixed(4)}
                       onChange={(e) => onChange({ ...value, [c.name]: (Number(e.target.value) || 0) / 100 })} />
                <span className={s.unit}>points</span></>
            : <input type="number" step={0.001} value={value[c.name]}
                     onChange={(e) => onChange({ ...value, [c.name]: Number(e.target.value) || 0 })} />}
        </div>
      ))}
    </div>
  )
}
