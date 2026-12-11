import { Fragment, useEffect, useState } from 'react'
import { api, usePolled } from '../api'
import type { SegmentColumn, SegmentCondition, SegmentDef, SegmentFeature, Segments } from '../types'

// A column to cut by, as typed: its cut points still text (a categorical one: by its values).
type Cut = { column: string; points: string }
// The segments as a tree: a column cut into pieces, any of which may be split again by
// another column - "a < 0.08 · b < 0.1", "a < 0.08 · b ≥ 0.1", "a ≥ 0.08".
type Tree = { top: Cut | null; splits: Record<string, Cut> }
type Piece = { key: string; label: string; cond: SegmentCondition }

const num = (x: number) => String(+x.toPrecision(6))

/** A cut's pieces: between its points (numeric), or each of its values, the rest and
 *  missing (categorical). */
function piecesOf(cut: Cut, info: SegmentColumn | undefined): Piece[] {
  const c = cut.column
  if (!info) return []
  if (info.kind === 'numeric') {
    const points = [...new Set(cut.points.split(/[,\s;]+/).map(Number).filter((x) => Number.isFinite(x)))]
      .sort((a, b) => a - b)
    if (!points.length) return [{ key: `${c}:all`, label: c, cond: { column: c } }]
    return [
      { key: `${c}:<${points[0]}`, label: `${c} < ${num(points[0])}`, cond: { column: c, hi: points[0] } },
      ...points.slice(1).map((hi, i) => ({
        key: `${c}:${points[i]}-${hi}`, label: `${c} ${num(points[i])} – ${num(hi)}`, cond: { column: c, lo: points[i], hi } })),
      { key: `${c}:>=${points[points.length - 1]}`, label: `${c} ≥ ${num(points[points.length - 1])}`,
        cond: { column: c, lo: points[points.length - 1] } },
    ]
  }
  const values = info.values.filter((v) => v !== '(missing)')
  return [
    ...values.map((v) => ({ key: `${c}=${v}`, label: `${c} = ${v}`, cond: { column: c, eq: v } as SegmentCondition })),
    ...(info.n_values > info.values.length
      ? [{ key: `${c}:other`, label: `${c} other`, cond: { column: c, not_in: values } as SegmentCondition }] : []),
    ...(info.values.includes('(missing)')
      ? [{ key: `${c}:missing`, label: `${c} missing`, cond: { column: c, missing: true } as SegmentCondition }] : []),
  ]
}
import { change, pct } from './EvalPanel'
import { metricChange, metricValue } from '../format'
import { HideButton, Properties, hideable, useHidden } from './Properties'
import s from './SegmentsPage.module.css'

// What the page shows, kept while the app is open.
const KEPT: { picked?: string[]; tree?: Tree; data?: Segments } = {}

const fmt = (x: number | null | undefined, digits = 4) =>
  x == null || !Number.isFinite(x) ? '–' : Math.abs(x) >= 1000 ? x.toLocaleString(undefined, { maximumFractionDigits: 0 })
    : x.toFixed(digits)
// What the target cases' row reads: the evaluation's inference on them.
const CASES_TIP = (labelled?: boolean) => labelled
  ? 'The target cases, as the evaluation\'s inference scored them - each case at its last row - on every metric'
  : 'The target cases, as the evaluation\'s inference scored them - each case at its last row. With no outcome in '
    + 'their rows, each capture column is the share of cases flagged past the model\'s own top-share cutoff of test; '
    + 'the other metrics need both outcomes. Run an inference on the evaluation to add this row.'
const when = (ts: number) => new Date(ts * 1000).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })

/**
 * Segmentation results - feature by feature. Pick evaluated features (each read from
 * its latest evaluation that kept its scores) and a column of the test data: a numeric
 * one is cut at the points typed (its quartiles to start), a categorical one by its
 * values. Each segment shows base on the metric chosen, and each feature's gain over
 * it - the whole of test first.
 */
export function SegmentsPage({ selected: _ }: { selected: string | null }) {
  const [features] = usePolled(api.segmentFeatures, [], 15000)
  const [columns] = usePolled(api.segmentColumns, [], 300000)
  const [picked, setPicked] = useState<string[]>(KEPT.picked ?? [])
  // One or two columns to cut by: two make every pair of their segments one.
  const [tree, setTree] = useState<Tree>(KEPT.tree ?? { top: null, splits: {} })
  const [data, setData] = useState<Segments | null>(KEPT.data ?? null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  Object.assign(KEPT, { picked, tree, data })

  const list = features ?? []
  // At first: the features that passed their verdict - else the first three.
  useEffect(() => {
    if (picked.length || !list.length) return
    const passed = list.filter((f) => f.verdict === 'PASS').map((f) => f.id)
    setPicked(passed.length ? passed : list.slice(0, 3).map((f) => f.id))
  }, [list.length])  // eslint-disable-line
  useEffect(() => { if (!tree.top && columns?.[0]) setTree({ top: fresh(columns[0]), splits: {} }) }, [columns])  // eslint-disable-line
  const infoOf = (name: string) => (columns ?? []).find((c) => c.name === name)
  // A numeric column starts cut at its quartiles - typed over as you like.
  const fresh = (c: SegmentColumn): Cut => ({
    column: c.name, points: c.kind === 'numeric' ? c.quartiles.slice(1, 4).map((q) => +q.toPrecision(4)).join(', ') : '' })
  const top = tree.top ? piecesOf(tree.top, infoOf(tree.top.column)) : []
  const setSplit = (key: string, cut: Cut | null) => {
    const splits = { ...tree.splits }
    if (cut) splits[key] = cut; else delete splits[key]
    setTree({ ...tree, splits })
  }
  // The segments sent: each top piece - or, split, each of its sub-pieces.
  const defs: SegmentDef[] = top.flatMap((p) => {
    const split = tree.splits[p.key]
    const subs = split ? piecesOf(split, infoOf(split.column)) : []
    return subs.length
      ? subs.map((q) => ({ label: `${p.label} · ${q.label}`, conditions: [p.cond, q.cond] }))
      : [{ label: p.label, conditions: [p.cond] }]
  })
  const tick = (id: string) => setPicked(picked.includes(id) ? picked.filter((x) => x !== id) : [...picked, id])
  const all = list.length > 0 && list.every((f) => picked.includes(f.id))

  const run = () => {
    if (!picked.length || !defs.length) return
    setBusy(true)
    setError(null)
    api.segments(picked, defs)
      .then((d) => setData(d))
      .catch((e) => setError(e.message))
      .finally(() => setBusy(false))
  }
  const byId = Object.fromEntries(list.map((f) => [f.id, f]))
  // The metric columns you chose to see (Properties, as on Metrics results).
  const visible = useHidden('autofe.segments.hidden')
  const metrics = (data?.metrics ?? []).filter((m) => visible.shown(m.name))
  // For the shading: each metric's largest change, and the highest segment rate.
  const largest = Object.fromEntries(metrics.map((m) => [m.name, Math.max(1e-12, ...(data?.segments ?? [])
    .flatMap((r) => (data?.picks ?? []).map((p) => Math.abs(r.features[p]?.[m.name]?.gain ?? 0))))]))
  const topRate = Math.max(1e-12, ...(data?.segments ?? []).filter((r) => !r.cases).map((r) => r.target_mean ?? 0))
  // A change's cell, tinted by how big it is against the column's largest - green
  // when better, red when worse.
  const shade = (g: number | null, name: string) => g == null || g === 0 ? undefined : {
    background: `color-mix(in srgb, ${g > 0 ? 'var(--j-good-ink)' : 'var(--j-danger)'} ${Math.round(6 + 22 * Math.min(1, Math.abs(g) / largest[name]))}%, transparent)` }
  const binary = (data?.segments[0]?.target_mean ?? 2) <= 1

  return (
    <div className={s.page}>
      <header className={s.header}>
        <div>
          <span className={`eyebrow ${s.eyebrow}`}>Step 4 · Evaluate</span>
          <h1 className={s.title}>Segmentation results</h1>
        </div>
      </header>
      <div className={s.body}>
        <section className={s.card}>
          <div className={s.cardHead}>
            <span className={s.cardTitle}>Features</span>
            <span className={s.meta}>{picked.length} of {list.length} picked · each by its latest evaluation</span>
          </div>
          {!list.length ? (
            <div className={s.empty}>No evaluated feature with its scores kept yet - evaluate features from the
              pool first (evaluations from before segmentation was added kept none).</div>
          ) : (
            <div className={s.pickScroll}>
              <table className={s.table}>
                <thead>
                  <tr>
                    <th className={s.box}>
                      <input type="checkbox" checked={all} title={all ? 'Clear' : 'Pick every one'}
                             ref={(el) => { if (el) el.indeterminate = picked.length > 0 && !all }}
                             onChange={() => setPicked(all ? [] : list.map((f) => f.id))} />
                    </th>
                    <th>Feature</th>
                    <th className={s.num}>Evaluated</th>
                  </tr>
                </thead>
                <tbody>
                  {list.map((f: SegmentFeature) => (
                    <tr key={f.id} className={`${s.pickRow} ${picked.includes(f.id) ? s.pickOn : ''}`} onClick={() => tick(f.id)}>
                      <td className={s.box}>
                        <input type="checkbox" checked={picked.includes(f.id)} onChange={() => tick(f.id)}
                               onClick={(e) => e.stopPropagation()} />
                      </td>
                      <td className={s.nameTd}>
                        <div className={s.nameCell}>
                          <code>{f.kind === 'combination' ? `⊕ ${f.name}` : f.name}</code>
                          <span className={s.desc} title={f.kind === 'combination' ? f.members.join(' + ') : f.description}>
                            {f.kind === 'combination' ? f.members.join(' + ') : f.description}</span>
                        </div>
                      </td>
                      <td className={`${s.num} ${s.dim}`}>{when(f.evaluated)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {list.length > 0 && (
            <div className={s.cutList}>
              {tree.top && (
                <CutControls label="Cut by" cut={tree.top} columns={columns ?? []} info={infoOf(tree.top.column)}
                             fresh={fresh} onChange={(top) => setTree({ top, splits: {} })} onEnter={run} />
              )}
              {/* Each piece, and - for any of them - a second column to split it by. */}
              <div className={s.pieces}>
                {top.map((p) => {
                  const split = tree.splits[p.key]
                  return (
                    <div key={p.key} className={s.piece}>
                      <span className={s.pieceLabel}>{p.label}</span>
                      {split ? (
                        <>
                          <CutControls label="split by" cut={split} columns={(columns ?? []).filter((x) => x.name !== tree.top?.column)}
                                       info={infoOf(split.column)} fresh={fresh}
                                       onChange={(next) => setSplit(p.key, next)} onEnter={run} />
                          <button className={s.textBtn} onClick={() => setSplit(p.key, null)}
                                  title="Keep this piece whole">× whole</button>
                        </>
                      ) : (
                        <button className={s.textBtn} disabled={(columns?.length ?? 0) < 2}
                                title="Cut this piece again by another column - the others stay as they are"
                                onClick={() => setSplit(p.key, fresh(columns!.find((x) => x.name !== tree.top?.column) ?? columns![0]))}>
                          + split by…</button>
                      )}
                    </div>
                  )
                })}
              </div>
              <div className={s.runRow}>
                <button className="btn primary" disabled={busy || !picked.length || !defs.length} onClick={run}>
                  {busy ? 'Cutting…' : `Show ${defs.length} segment${defs.length === 1 ? '' : 's'}`}</button>
              </div>
            </div>
          )}
          {error && <div className={s.error}>{error}</div>}
        </section>

        {data && (
          <section className={s.card}>
            <div className={s.cardHead}>
              <span className={s.cardTitle}>By {data.columns.join(' and ')}</span>
              <Properties columns={(data.metrics).map((m) => ({ key: m.name, label: m.label }))} state={visible} />
            </div>
            <div className={s.scroll}>
              <table className={s.table}>
                <thead>
                  <tr>
                    <th>Segment / feature</th>
                    <th className={s.num}>Rows</th>
                    <th className={s.num}>{binary ? 'Rate' : 'Target mean'}</th>
                    {metrics.map((m, k) => (
                      <th key={m.name} className={`${s.num} ${k === 0 ? s.first : ''} ${hideable}`}
                          title={m.higher_is_better ? undefined : 'Lower is better: a fall is negative, and green'}>
                        {m.label}
                        <HideButton label={m.label} onHide={() => visible.toggle(m.name)} />
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {data.segments.map((r, i) => (
                    <Fragment key={r.label}>
                      <tr className={`${s.segRow} ${i === 0 ? s.whole : ''} ${r.cases ? s.casesRow : ''} ${r.thin ? s.thin : ''}`}
                          title={r.cases ? CASES_TIP(r.labelled) : r.thin ? 'Few rows or one outcome: read with care' : undefined}>
                        <td>{r.label}<span className={s.baseTag}>{r.cases && !r.labelled ? 'base · share flagged' : 'base'}</span></td>
                        <td className={s.num}>{r.n.toLocaleString()}{r.cases ? ' cases' : ''}</td>
                        <td className={s.num}>
                          {binary && !r.cases && r.target_mean != null && (
                            <span className={s.rateBar}><i style={{ width: `${(r.target_mean / topRate) * 100}%` }} /></span>)}
                          {binary ? pct(r.target_mean) : fmt(r.target_mean, 2)}</td>
                        {metrics.map((m, k) => (
                          <td key={m.name} className={`${s.num} ${s.baseVal} ${k === 0 ? s.first : ''}`}>{metricValue(m.name, r.base[m.name])}</td>
                        ))}
                      </tr>
                      {data.picks.map((p) => (
                        <tr key={p} className={r.thin ? s.thin : ''}>
                          <td className={s.featCell} title={byId[p]?.description}>
                            Δ {byId[p]?.kind === 'combination' ? `⊕ ${byId[p]?.name}` : byId[p]?.name ?? p}</td>
                          <td /><td />
                          {metrics.map((m, k) => {
                            const v = r.features[p]?.[m.name]
                            const g = v?.gain ?? null
                            return (
                              <td key={m.name} className={`${s.num} ${k === 0 ? s.first : ''}`}
                                  title={v?.value == null ? undefined : `with it: ${metricValue(m.name, v.value)}`}>
                                {g == null ? '–' : (
                                  <span className={`${s.delta} ${g > 0 ? s.up : g < 0 ? s.down : s.zero}`} style={shade(g, m.name)}>
                                    {metricChange(m.name, change(g, m.higher_is_better))}</span>)}</td>
                            )
                          })}
                        </tr>
                      ))}
                    </Fragment>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </div>
    </div>
  )
}

/** A column and where to cut it: its points (numeric), or its values (categorical). */
function CutControls({ label, cut, columns, info, fresh, onChange, onEnter }: {
  label: string; cut: Cut; columns: SegmentColumn[]; info: SegmentColumn | undefined
  fresh: (c: SegmentColumn) => Cut; onChange: (cut: Cut) => void; onEnter: () => void
}) {
  return (
    <div className={s.controls}>
      <label>{label}
        <select value={cut.column} onChange={(e) => {
          const next = columns.find((x) => x.name === e.target.value)
          if (next) onChange(fresh(next))
        }}>
          {columns.map((x) => (
            <option key={x.name} value={x.name}>{x.name}{x.kind === 'categorical' ? ` (${x.n_values} values)` : ''}</option>
          ))}
        </select>
      </label>
      {info?.kind === 'numeric' && (
        <label title={`Its range: ${fmt(info.quartiles[0], 2)} to ${fmt(info.quartiles[4], 2)}`}>at
          <input className={s.cuts} value={cut.points} onChange={(e) => onChange({ ...cut, points: e.target.value })}
                 placeholder="cut points, e.g. 600, 700" onKeyDown={(e) => e.key === 'Enter' && onEnter()} />
        </label>
      )}
      {info?.kind === 'categorical' && <span className={s.meta}>each of its values</span>}
    </div>
  )
}
