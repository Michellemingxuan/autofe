import { useEffect, useMemo, useState } from 'react'
import { api, rerunDraft, streamUrl, useEventStream } from '../api'
import { deriveRun } from '../derive'
import { Trace } from './Trace'
import { Timeline } from './Timeline'
import { ConfirmButton } from './ConfirmButton'
import { LlmCalls } from './LlmCalls'
import s from './RunPage.module.css'
import { isRate, points } from '../format'

const STATUS_LABEL: Record<string, string> = {
  idle: 'loading', running: 'in progress', waiting: 'waiting for you', done: 'finished', error: 'error',
}

/** One direction: what the agent is doing (trace) beside where it is (timeline). */
export function RunPage({ runId, onChange, onDeleted, onRerun }: {
  runId: string; onChange: () => void; onDeleted: () => void
  onRerun: () => void                  // opens the direction form, filled in
}) {
  const { events, connected, gone } = useEventStream(streamUrl.run(runId))
  const view = useMemo(() => deriveRun(events), [events])
  const [jumpTo, setJumpTo] = useState<{ id: number; n: number } | null>(null)
  const [inView, setInView] = useState<number | null>(null)
  const [calls, setCalls] = useState(false)          // the model-call trace, open

  // The rail's counts change when a run finishes or verifies a feature.
  const verified = view.ledger.filter((r) => r.verified && !r.deleted).length
  useEffect(onChange, [view.status, verified])

  const live = view.status === 'running' || view.status === 'waiting'
  if (gone && !events.length) {
    return (
      <div className={s.page}>
        <div className={s.gone}>This run no longer exists - it may have been deleted. Pick another
          direction on the left, or start a new one.</div>
      </div>
    )
  }
  const l3 = view.params?.levels?.length === 1 && view.params.levels[0] === 'L3'
  const p = view.params
  const kept = view.requests.filter((r) => r.status === 'kept').length
  // A result is a verified feature or a kept request - a mixed run has both kinds.
  const mixed = !l3 && !!p?.levels.includes('L3')
  const unit = l3 ? 'kept' : mixed ? 'results' : 'verified'

  return (
    <div className={s.page}>
      <header className={s.header}>
        <div className={s.headText}>
          <span className={`eyebrow ${s.eyebrow}`}>Discover · direction</span>
          <div className={s.titleRow}>
            <h1 className={s.title}>{runId}</h1>
            <span className={`${s.pill} ${s[view.status]}`}>
              <span className={s.pillDot} />{STATUS_LABEL[view.status]}
            </span>
            {!connected && live && <span className={s.offline}>reconnecting…</span>}
          </div>
          {/* The direction can be a paragraph: up to two lines, the rest on hover. */}
          <div className={s.direction} title={view.direction}>{view.direction || 'Loading…'}</div>
          {view.explore && (
            <div className={s.themes} title="An open exploration: the agent draws a theme per round, the least explored first">
              {view.themes.length
                ? view.themes.map((t) => (
                    <span key={t.round} className={s.theme} title={t.case ? `a pattern of the case ${t.case.split('/').pop()}` : undefined}>
                      <i>round {t.round}</i>{t.theme}{t.case && <i> · case {t.case.split('/').pop()}</i>}
                      {t.exploredBefore > 0 && <i> · explored {t.exploredBefore}× before</i>}
                    </span>))
                : <span className={s.themeWait}>drawing the first theme…</span>}
            </div>
          )}
          {p && (
            <div className={s.params}>
              <span>{p.model}</span><span>{p.engine}</span>
              <span title={view.quota && Object.keys(view.quota).length > 1
                ? 'Intents split by level at random, weighted L2 > L1 > L3' : undefined}>
                {view.quota && Object.keys(view.quota).length > 1
                  ? Object.entries(view.quota).map(([lv, n]) => `${lv} ×${n}`).join(' · ')
                  : p.levels.join(' · ')}</span>
              {p.case_area && <span title={`Drawn from every reviewed case of ${p.case_area}`}>cases of {p.case_area}</span>}
              {p.mode === 'no_model' && <span title="No model data: a feature is verified once its script runs on the cases">no screening</span>}
              {!l3 && p.mode !== 'no_model' && p.screen_metrics && Object.entries(p.screen_metrics).map(([m, least]) => (
                <span key={m}>{m === 'adj_gini' ? 'Gini' : m} Δ &gt; {isRate(m) ? `${points(least)} pts` : least}</span>
              ))}
              {!l3 && p.mode !== 'no_model' && !p.screen_metrics && <span>Gini Δ &gt; {p.min_gini_gain}</span>}
              {!l3 && p.mode !== 'no_model' && !p.screen_metrics && p.min_capture_gain != null && <span>capture Δ &gt; {p.min_capture_gain}</span>}
              {!l3 && p.max_complexity && p.max_complexity !== 'complex' && (
                <span>complexity ≤ {p.max_complexity}</span>
              )}
              <span>{p.sources.length ? p.sources.join(', ') : 'no sources'}</span>
            </div>
          )}
        </div>
        <div className={s.headRight}>
          <div className={s.counter}>
            <span className={`${s.num} ${s.good}`}>{verified + kept}</span>
            <span className={s.of}>/ {view.K || '–'} {unit}
              {mixed && <span className={s.split}> · {verified} L1/L2, {kept} L3</span>}</span>
          </div>
          <div className={s.counter} title="features screened and data requests proposed">
            <span className={s.num}>{view.ledger.length + view.requests.length}</span>
            <span className={s.of}>{view.maxAttempts ? `/ ${view.maxAttempts} ` : ''}attempts</span>
          </div>
          <div className={s.actions}>
            {live && <button className={s.stop} onClick={() => api.cancel('runs', runId)}>Stop</button>}
            {l3 && view.requests.length > 0 && (
              <a className={s.action} href={api.requestsUrl(runId)} download
                 title="The kept requests' SQL and rationale, as markdown">Download</a>
            )}
            {!live && view.status !== 'idle' && view.params && (
              <button className={s.action} title="Open the direction form, filled in - the new run replaces this one"
                      onClick={() => {
                        rerunDraft.set({ direction: view.explore ? '' : view.direction, params: view.params!, replaces: runId })
                        onRerun()
                      }}>Re-run</button>
            )}
            {!live && view.status !== 'idle' && (
              <ConfirmButton label="Delete" confirm="Delete this direction and its intents?"
                             onConfirm={async () => { await api.deleteRun(runId); onDeleted() }} />
            )}
          </div>
        </div>
      </header>

      <div className={s.body}>
        <div className={s.traceWrap}>
          <Trace jobKind="runs" jobId={runId} view={view} jumpTo={jumpTo} onInView={setInView}
                 onDeleteIntent={async (name) => { await api.deleteIntent(runId, name); onChange() }} />
          {/* For development and demos, not the user's work - kept out of the way. */}
          <button className={s.callsLink} onClick={() => setCalls(true)}
                  title="Every model call of this run: what went in, what came out, tokens and time">model calls</button>
        </div>
        <Timeline view={view} inView={inView}
                  onSelect={(id) => setJumpTo({ id, n: Date.now() })} />
      </div>
      {calls && <LlmCalls runId={runId} onClose={() => setCalls(false)} />}
    </div>
  )
}
