import { Fragment, useEffect, useMemo, useState } from 'react'
import { api, usePolled } from '../api'
import type { CurvePoint, PluginEntry, Preliminary, PreliminarySide, SetupField } from '../types'
import { pct, signed } from './EvalPanel'
import s from './PreliminaryPage.module.css'

const BINS = [7, 14, 30, 60, 90]
const WINDOWS = [90, 180, 365, 730]
// The series' colours: the feature first, then each comparison added.
const COLOURS = ['#2563eb', '#d97706', '#7c3aed', '#059669', '#db2777', '#0891b2']

const fmt = (x: number | null | undefined, format: PluginEntry['format'] = 'number') =>
  x == null || !Number.isFinite(x) ? '–'
    : format === 'signed' ? signed(x, 4)
    : format === 'pct' ? pct(x)
    : format === 'signed_pct' ? `${x >= 0 ? '+' : ''}${(x * 100).toFixed(1)}%`
    : Math.abs(x) >= 1000 ? x.toLocaleString(undefined, { maximumFractionDigits: 0 }) : x.toFixed(4)

/**
 * Step 4, preliminary results - feature by feature, before any evaluation. Features
 * picked from the pool are computed on the target cases (positive) and set against
 * non-cases of the screen sample (negative): how each differs between the groups -
 * beside the scores the cases already carry - and whether it reacts as a case's
 * event nears while the non-cases stay level. The statistics are the registered
 * ones: a use case adds its own in its plugins file.
 */
export function PreliminaryPage() {
  const [pool] = usePolled(api.features, [], 10000)
  const [plugins] = usePolled(api.plugins, [], 60000)
  const [picked, setPicked] = useState<string[]>([])
  const [query, setQuery] = useState('')
  const [bin, setBin] = useState(30)
  const [reach, setReach] = useState(365)
  const [asked, setAsked] = useState<string[]>([])     // the features of the result shown
  const [data, setData] = useState<Preliminary | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const load = (keys: string[]) => {
    if (!keys.length) return
    setBusy(true)
    setError(null)
    api.preliminary(keys, bin, reach)
      .then((d) => { setData(d); setAsked(keys) })
      .catch((e) => setError(e.message))
      .finally(() => setBusy(false))
  }
  // A new bin or window redraws what is shown.
  useEffect(() => { load(asked) }, [bin, reach])  // eslint-disable-line

  const features = pool ?? []
  const q = query.trim().toLowerCase()
  const listed = features.filter((f) => !q || `${f.name} ${f.direction} ${f.description}`.toLowerCase().includes(q))
  const toggle = (key: string) =>
    setPicked(picked.includes(key) ? picked.filter((k) => k !== key) : [...picked, key])
  const stats = plugins?.statistics ?? []
  const changed = picked.join() !== asked.join()

  return (
    <div className={s.page}>
      <header className={s.header}>
        <div className={s.headText}>
          <span className={`eyebrow ${s.eyebrow}`}>Step 4 · Evaluate</span>
          <h1 className={s.title}>Preliminary results</h1>
          <p className={s.desc}>
            Feature by feature, before any evaluation: pick features from the pool. Each is computed
            on the target cases and set against non-cases - how it differs between the groups, and
            whether it reacts as a case's event nears where the scores the cases carry may not.
          </p>
        </div>
        <div className={s.controls}>
          <label>Bin
            <select value={bin} onChange={(e) => setBin(Number(e.target.value))}>
              {BINS.map((b) => <option key={b} value={b}>{b} days</option>)}
            </select>
          </label>
          <label>Window
            <select value={reach} onChange={(e) => setReach(Number(e.target.value))}>
              {WINDOWS.map((w) => <option key={w} value={w}>{w} days</option>)}
            </select>
          </label>
        </div>
      </header>
      <div className={s.body}>
        <CaseSettings onApplied={() => load(asked)} />
        <section className={s.card}>
          <div className={s.cardHead}>
            <span className={s.cardTitle}>Features</span>
            <span className={s.meta}>{picked.length} of {features.length} picked · computed on the cases once,
              kept until the feature's code or the cases' files change</span>
          </div>
          {!features.length ? (
            <div className={s.empty}>No verified feature yet - run a direction first.</div>
          ) : (
            <>
              <input className={s.search} placeholder="Filter by name, direction or description"
                     value={query} onChange={(e) => setQuery(e.target.value)} />
              <div className={s.pickList}>
                {listed.map((f) => (
                  <label key={f.key} className={s.pick}>
                    <input type="checkbox" checked={picked.includes(f.key)} onChange={() => toggle(f.key)} />
                    <code>{f.name}</code>
                    <span className={s.pickMeta}>{f.direction}</span>
                  </label>
                ))}
                {!listed.length && <div className={s.meta}>No feature matches.</div>}
              </div>
              <div className={s.pickActions}>
                <button className="btn primary" disabled={!picked.length || busy || (!changed && !!data)}
                        onClick={() => load(picked)}>
                  {busy ? 'Computing on the cases…' : `Analyse ${picked.length || ''} feature${picked.length === 1 ? '' : 's'}`}
                </button>
                {picked.length > 0 && <button className="btn" onClick={() => setPicked([])}>Clear</button>}
              </div>
            </>
          )}
        </section>
        {error && <div className={s.error}>{error}</div>}
        {data && (
          <>
            <div className={s.groups}>
              <span><b>{data.groups.positive}</b> cases · positive</span>
              <span><b>{data.groups.negative.toLocaleString()}</b> non-cases · negative (screen sample)</span>
              <span>lined up on <b>{data.event}</b></span>
            </div>
            {data.notes.map((n) => <div key={n} className={s.note}>{n}</div>)}
            <StatsTable data={data} stats={stats} />
            <Curves data={data} />
          </>
        )}
      </div>
    </div>
  )
}

const EVENT = 'discovery.additional_data.target_cases.event_column'
const COMPARE = 'discovery.additional_data.target_cases.compare'
const NEGATIVES = 'discovery.additional_data.target_cases.negatives'

/** The cases' settings for this page - the event they line up on, the scores they
 *  are drawn beside, how many non-cases - chosen from the columns the cases carry. */
function CaseSettings({ onApplied }: { onApplied: () => void }) {
  const [setup, refresh] = usePolled(api.setup, [], 60000)
  const [cases] = usePolled(api.targetCases, [], 60000)
  const fields = Object.fromEntries((setup?.blocks.find((b) => b.key === 'preliminary')?.fields ?? [])
    .map((f) => [f.key, f])) as Record<string, SetupField>
  const [event, setEvent] = useState('')
  const [compare, setCompare] = useState<string[]>([])
  const [negatives, setNegatives] = useState('')
  const [saving, setSaving] = useState(false)
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null)
  const saved = {
    event: String(fields[EVENT]?.value ?? ''),
    compare: (fields[COMPARE]?.value as string[] | undefined) ?? [],
    negatives: String(fields[NEGATIVES]?.value ?? ''),
  }
  useEffect(() => {
    setEvent(saved.event)
    setCompare(saved.compare)
    setNegatives(saved.negatives)
  }, [setup])  // eslint-disable-line
  if (!fields[EVENT]) return null

  const columns = cases?.extra_columns ?? []
  const scores = [...new Set([...columns.filter((c) => c.numeric).map((c) => c.name),
                              ...saved.compare, ...compare])]
  const edits: Record<string, unknown> = {}
  if (event !== saved.event) edits[EVENT] = event
  if (compare.join() !== saved.compare.join()) edits[COMPARE] = compare
  if (negatives !== saved.negatives) edits[NEGATIVES] = Number(negatives)
  const apply = async () => {
    setSaving(true)
    setMessage(null)
    try {
      await api.applySetup(edits)
      setMessage({ ok: true, text: 'Saved' })
      refresh()
      onApplied()
    } catch (e: any) {
      setMessage({ ok: false, text: e.message })
    } finally {
      setSaving(false)
    }
  }
  return (
    <section className={s.card}>
      <div className={s.cardHead}>
        <span className={s.cardTitle}>Cases</span>
        {cases && !cases.error && <span className={s.meta}>{cases.cases} target cases</span>}
      </div>
      <div className={s.settings}>
        <label title={fields[EVENT].help}>Event date
          <select value={event} onChange={(e) => setEvent(e.target.value)}>
            <option value="">each case's last row</option>
            {columns.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
            {event && !columns.some((c) => c.name === event) && <option value={event}>{event}</option>}
          </select>
        </label>
        <label title={fields[NEGATIVES].help}>Non-cases sampled
          <input type="number" min={10} step={100} value={negatives}
                 onChange={(e) => setNegatives(e.target.value)} />
        </label>
      </div>
      <div className={s.settings} title={fields[COMPARE].help}>
        <span className={s.settingLabel}>Comparison scores</span>
        {scores.length
          ? scores.map((c) => (
            <label key={c} className={`${s.scoreChip} ${compare.includes(c) ? s.scoreOn : ''}`}>
              <input type="checkbox" checked={compare.includes(c)}
                     onChange={() => setCompare(compare.includes(c) ? compare.filter((x) => x !== c) : [...compare, c])} />
              {c}
            </label>
          ))
          : <span className={s.meta}>the cases carry no column beyond the model's</span>}
      </div>
      <div className={s.pickActions}>
        <button className="btn primary" disabled={saving || !Object.keys(edits).length} onClick={apply}>
          {saving ? 'Saving…' : 'Apply'}</button>
        {message && <span className={message.ok ? s.meta : s.error}>{message.text}</span>}
      </div>
    </section>
  )
}

const num = (v: number | string | null | undefined) => (typeof v === 'number' ? v : null)
const REACT_TIP = 'The threshold that separates the groups best, on the side the separation found - '
  + 'where the share of positives past it most exceeds the share of negatives. The share of each '
  + 'group past it is how many of its cases the feature reacts for.'

function StatsTable({ data, stats }: { data: Preliminary; stats: PluginEntry[] }) {
  const series = [...data.features.map((f) => f.column), ...data.compare]
  // The two reaction shares follow the separation; at the end when no separation is shown.
  const at = stats.findIndex((x) => x.name === 'separation')
  const split = at < 0 ? stats.length : at + 1
  const reactHeads = (
    <>
      <th className={s.num} title={REACT_TIP}>Positives reacting</th>
      <th className={s.num} title={REACT_TIP}>Negatives reacting</th>
    </>
  )
  const reactCells = (row: Record<string, number | string | null>) => {
    const tip = row.cutoff_side && num(row.cutoff) != null
      ? `reacts: value ${row.cutoff_side === '>=' ? '≥' : '≤'} ${fmt(num(row.cutoff))}` : undefined
    return (
      <>
        <td className={`${s.num} ${s.react}`} title={tip}>{pct(num(row.react_pos))}</td>
        <td className={s.num} title={tip}>{pct(num(row.react_neg))}</td>
      </>
    )
  }
  return (
    <section className={s.card}>
      <div className={s.cardHead}>
        <span className={s.cardTitle}>Positive vs negative</span>
        <span className={s.meta}>each case and non-case at its last row · reacting: past the threshold that separates the groups best · {stats.length} statistics
          {stats.some((x) => x.source !== 'built-in') ? ' · some from the use case\'s plugins' : ''}</span>
      </div>
      <table className={s.table}>
        <thead>
          <tr>
            <th>Series</th>
            <th className={s.num}>n pos / neg</th>
            {stats.map((st, i) => (
              <Fragment key={st.name}>
                <th className={s.num}
                    title={[st.help, st.source !== 'built-in' ? `from ${st.source}` : ''].filter(Boolean).join(' · ')}>
                  {st.label}</th>
                {i + 1 === split && reactHeads}
              </Fragment>
            ))}
            {split === 0 && reactHeads}
            <th className={s.num}>Missing pos / neg</th>
          </tr>
        </thead>
        <tbody>
          {series.map((name) => {
            const row = data.stats[name] ?? {}
            return (
              <tr key={name}>
                <td><code>{name}</code>{data.compare.includes(name) && <span className={s.tag}>score</span>}</td>
                <td className={s.num}>{num(row.n_pos) ?? '–'} / {num(row.n_neg) ?? '–'}</td>
                {stats.map((st, i) => (
                  <Fragment key={st.name}>
                    <td className={s.num}>{fmt(num(row[st.name]), st.format)}</td>
                    {i + 1 === split && reactCells(row)}
                  </Fragment>
                ))}
                {split === 0 && reactCells(row)}
                <td className={s.num}>{pct(num(row.missing_pos))} / {pct(num(row.missing_neg))}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </section>
  )
}

type Point = { days: number; y: number | null; lo: number | null; hi: number | null }
type Line = { name: string; colour: string; pts: Point[] }

function Curves({ data }: { data: Preliminary }) {
  const columns = data.features.map((f) => f.column)
  const [feature, setFeature] = useState(columns[0] ?? '')
  const [compareWith, setCompareWith] = useState<string[]>(data.compare.slice(0, 1))
  const [normalised, setNormalised] = useState(true)
  const [mode, setMode] = useState<'groups' | 'cases'>('groups')
  const positives = Object.keys(data.timelines.positive).sort()
  const negatives = Object.keys(data.timelines.negative)       // most rows first
  const [pos, setPos] = useState(positives[0] ?? '')
  const [neg, setNeg] = useState(negatives[0] ?? '')
  useEffect(() => {
    if (!columns.includes(feature)) setFeature(columns[0] ?? '')
    if (!positives.includes(pos)) setPos(positives[0] ?? '')
    if (!negatives.includes(neg)) setNeg(negatives[0] ?? '')
  }, [data])  // eslint-disable-line
  const others = [...columns.filter((f) => f !== feature), ...data.compare]
  const shown = [feature, ...compareWith.filter((c) => c !== feature && others.includes(c))].filter(Boolean)
  // Raw values of different series do not share a scale: one at a time unless normalised.
  const plotted = normalised ? shown : shown.slice(0, 1)

  // One set of lines per panel - the cases, the non-cases - on one shared axis.
  const panels = useMemo(() => {
    const side = (group: PreliminarySide, one: string) => plotted.map((name, i): Line => {
      const ref = data.negatives[name]
      const z = (v: number | null | undefined) =>
        v == null ? null : normalised ? (ref?.std ? (v - (ref.mean ?? 0)) / ref.std : null) : v
      const pts: Point[] = mode === 'cases'
        ? (data.timelines[group][one] ?? []).map((r) => ({ days: r.days, y: z(r[name]), lo: null, hi: null }))
        : (data.curves[group][name] ?? []).map((p: CurvePoint) => normalised
          ? { days: p.days, y: p.z ?? null, lo: p.z25 ?? null, hi: p.z75 ?? null }
          : { days: p.days, y: p.median ?? null, lo: p.q25 ?? null, hi: p.q75 ?? null })
      return { name, colour: COLOURS[i % COLOURS.length], pts }
    })
    return { positive: side('positive', pos), negative: side('negative', neg) }
  }, [data, plotted.join(), normalised, mode, pos, neg])  // eslint-disable-line

  const ref = plotted[0] ? data.negatives[plotted[0]] : undefined
  const band = normalised ? { lo: -1, hi: 1, mid: 0 }
    : ref?.n ? { lo: ref.q25 ?? 0, hi: ref.q75 ?? 0, mid: ref.median ?? 0 } : null
  const ys = [...[...panels.positive, ...panels.negative].flatMap((l) => l.pts.flatMap((p) => [p.y, p.lo, p.hi])),
              band?.lo, band?.hi].filter((v): v is number => v != null && Number.isFinite(v))
  const domain: [number, number] = ys.length ? [Math.min(...ys), Math.max(...ys)] : [0, 1]

  return (
    <section className={s.card}>
      <div className={s.cardHead}>
        <span className={s.cardTitle}>Over the days before the event</span>
        <span className={s.meta}>{mode === 'groups'
          ? `each group's median per ${data.bin_days}-day bin, its quartiles shaded; a non-case lines up on its last row`
          : 'one case beside one non-case, row by row'} · both panels on one axis</span>
      </div>
      <div className={s.chartControls}>
        <div className={s.segment}>
          <button className={mode === 'groups' ? s.segOn : ''} onClick={() => setMode('groups')}
                  title="Every case against every non-case, binned">Groups</button>
          <button className={mode === 'cases' ? s.segOn : ''} onClick={() => setMode('cases')}
                  title="One positive case beside one negative">Two cases</button>
        </div>
        <label>Feature
          <select value={feature} onChange={(e) => setFeature(e.target.value)}>
            {[...columns, ...data.compare].map((f) => <option key={f}>{f}</option>)}
          </select>
        </label>
        <span className={s.compareLabel}>Compare with</span>
        {others.map((c) => (
          <label key={c} className={s.check}>
            <input type="checkbox" checked={compareWith.includes(c)}
                   onChange={() => setCompareWith(compareWith.includes(c)
                     ? compareWith.filter((x) => x !== c) : [...compareWith, c])} />
            <code>{c}</code>
          </label>
        ))}
        <div className={s.segment}>
          <button className={normalised ? s.segOn : ''} onClick={() => setNormalised(true)}
                  title="Each series in the negatives' standard deviations from their mean: one axis for all">
            Normalised</button>
          <button className={!normalised ? s.segOn : ''} onClick={() => setNormalised(false)}
                  title="The values themselves - one series at a time">Raw</button>
        </div>
      </div>
      {!normalised && shown.length > 1 && (
        <div className={s.meta}>Raw shows {shown[0]} alone - switch to Normalised to read the comparisons beside it.</div>
      )}
      <div className={s.panels}>
        <div className={s.panel}>
          <div className={s.panelHead}>
            <span className={s.panelTitle}>Positive · {mode === 'cases' ? 'case' : `${data.groups.positive} cases`}</span>
            {mode === 'cases' && (
              <select value={pos} onChange={(e) => setPos(e.target.value)}>
                {positives.map((c) => <option key={c} value={c}>{c} · {data.timelines.positive[c].length} rows</option>)}
              </select>
            )}
          </div>
          <Chart window={data.window} lines={panels.positive} band={band} domain={domain} empty={plotted[0]} />
        </div>
        <div className={s.panel}>
          <div className={s.panelHead}>
            <span className={s.panelTitle}>Negative · {mode === 'cases' ? 'non-case'
              : `${data.groups.negative.toLocaleString()} non-cases`}</span>
            {mode === 'cases' && (
              <select value={neg} onChange={(e) => setNeg(e.target.value)}>
                {negatives.map((c) => <option key={c} value={c}>{c} · {data.timelines.negative[c].length} rows</option>)}
              </select>
            )}
          </div>
          <Chart window={data.window} lines={panels.negative} band={band} domain={domain} empty={plotted[0]} />
        </div>
      </div>
      <div className={s.legend}>
        {plotted.map((name, i) => (
          <span key={name}><i style={{ background: COLOURS[i % COLOURS.length] }} />{name}
            {data.compare.includes(name) ? ' (score)' : ''}</span>
        ))}
        <span><i className={s.negSwatch} />non-cases overall {normalised ? '(mean ± 1 sd)' : '(quartiles)'}</span>
      </div>
    </section>
  )
}

const W = 520, H = 280, PAD = { l: 48, r: 12, t: 12, b: 30 }

function Chart({ window, lines, band, domain, empty }: {
  window: number; lines: Line[]; band: { lo: number; hi: number; mid: number } | null
  domain: [number, number]; empty: string | undefined
}) {
  const [hover, setHover] = useState<number | null>(null)
  if (!lines.some((l) => l.pts.some((p) => p.y != null))) {
    return <div className={s.empty}>Nothing to draw{empty ? `: ${empty} has no values here` : ''}.</div>
  }
  const [y0, y1] = domain
  const span = y1 - y0 || 1
  const x = (days: number) => PAD.l + (1 - days / window) * (W - PAD.l - PAD.r)
  const y = (v: number) => PAD.t + (1 - (v - (y0 - span * 0.05)) / (span * 1.1)) * (H - PAD.t - PAD.b)
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(window * f))
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => y0 - span * 0.05 + span * 1.1 * f)
  const days = [...new Set(lines.flatMap((l) => l.pts.map((p) => p.days)))].sort((a, b) => b - a)
  const tipX = hover == null ? 0 : Math.min(x(hover) + 8, W - 200)

  return (
    <svg className={s.chart} viewBox={`0 0 ${W} ${H}`}
         onMouseLeave={() => setHover(null)}
         onMouseMove={(e) => {
           const box = (e.currentTarget as SVGSVGElement).getBoundingClientRect()
           const px = ((e.clientX - box.left) / box.width) * W
           const near = days.reduce<number | null>((best, d) =>
             best == null || Math.abs(x(d) - px) < Math.abs(x(best) - px) ? d : best, null)
           setHover(near)
         }}>
      {yTicks.map((v) => (
        <g key={v}>
          <line x1={PAD.l} x2={W - PAD.r} y1={y(v)} y2={y(v)} className={s.grid} />
          <text x={PAD.l - 6} y={y(v) + 4} className={s.axis} textAnchor="end">{v.toFixed(Math.abs(span) < 10 ? 2 : 0)}</text>
        </g>
      ))}
      {ticks.map((d) => (
        <text key={d} x={x(d)} y={H - 10} className={s.axis}
              textAnchor={d === 0 ? 'end' : d === window ? 'start' : 'middle'}>{d === 0 ? 'event' : `-${d}d`}</text>
      ))}
      {band && (
        <>
          <rect x={PAD.l} width={W - PAD.l - PAD.r} y={y(band.hi)} height={Math.max(1, y(band.lo) - y(band.hi))}
                className={s.negBand} />
          <line x1={PAD.l} x2={W - PAD.r} y1={y(band.mid)} y2={y(band.mid)} className={s.negLine} />
        </>
      )}
      {lines.map((l) => {
        const ok = l.pts.filter((p) => p.y != null)
        const banded = ok.filter((p) => p.lo != null && p.hi != null)
        const area = banded.length > 1
          ? `M${banded.map((p) => `${x(p.days)},${y(p.hi!)}`).join('L')}L${[...banded].reverse()
              .map((p) => `${x(p.days)},${y(p.lo!)}`).join('L')}Z` : ''
        return (
          <g key={l.name}>
            {area && <path d={area} fill={l.colour} opacity={0.12} />}
            <path d={`M${ok.map((p) => `${x(p.days)},${y(p.y!)}`).join('L')}`} fill="none"
                  stroke={l.colour} strokeWidth={2} />
            {ok.map((p, j) => <circle key={j} cx={x(p.days)} cy={y(p.y!)} r={hover === p.days ? 4 : 2.5}
                                      fill={l.colour} />)}
          </g>
        )
      })}
      {hover != null && (
        <g>
          <line x1={x(hover)} x2={x(hover)} y1={PAD.t} y2={H - PAD.b} className={s.hoverLine} />
          <text x={tipX} y={PAD.t + 12} className={s.hoverText}>
            {hover === 0 ? 'at the event' : `${hover} days before`}
            {lines.map((l) => {
              const p = l.pts.find((q) => q.days === hover)
              return <tspan key={l.name} x={tipX} dy={15} fill={l.colour}>
                {l.name}: {p?.y == null ? '–' : p.y.toFixed(3)}</tspan>
            })}
          </text>
        </g>
      )}
    </svg>
  )
}
