import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import { api, usePolled } from '../api'
import type { CurvePoint, PluginEntry, Preliminary, PreliminarySide } from '../types'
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
// What the page shows, kept while the app is open: leaving for another page and
// coming back finds it as it was.
const KEPT = new Map<string, unknown>()
function useKept<T>(key: string, initial: T): [T, (v: T | ((old: T) => T)) => void] {
  const [value, setValue] = useState<T>(() => (KEPT.has(key) ? (KEPT.get(key) as T) : initial))
  const set = (v: T | ((old: T) => T)) => setValue((old) => {
    const next = typeof v === 'function' ? (v as (old: T) => T)(old) : v
    KEPT.set(key, next)
    return next
  })
  return [value, set]
}

export function PreliminaryPage() {
  const [pool] = usePolled(api.features, [], 10000)
  const [plugins] = usePolled(api.plugins, [], 60000)
  const [picked, setPicked] = useKept<string[]>('picked', [])
  const [query, setQuery] = useKept('query', '')
  const [bin, setBin] = useKept('bin', 30)
  const [reach, setReach] = useKept('reach', 365)
  const [asked, setAsked] = useKept<string[]>('asked', [])     // the features of the result shown
  const [compare, setCompare] = useKept<string[] | null>('compare', null)   // null: the config's
  const [seed, setSeed] = useKept('seed', 0)                     // which non-cases are drawn
  const [data, setData] = useKept<Preliminary | null>('data', null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const load = (keys: string[], cmp: string[] | null = compare, draw: number = seed) => {
    if (!keys.length) return
    setBusy(true)
    setError(null)
    api.preliminary(keys, bin, reach, cmp, draw)
      .then((d) => { setData(d); setAsked(keys); setCompare(d.compare) })
      .catch((e) => setError(e.message))
      .finally(() => setBusy(false))
  }
  // A new bin or window redraws what is shown - not coming back to the page.
  const mounted = useRef(false)
  useEffect(() => {
    if (mounted.current) load(asked)
    mounted.current = true
  }, [bin, reach])  // eslint-disable-line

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
            {data.notes.map((n) => <div key={n} className={s.note}>{n}</div>)}
            <StatsTable data={data} stats={stats} />
            <Curves data={data} busy={busy} onCompare={(cmp) => load(asked, cmp)}
                    onResample={() => { const draw = seed + 1; setSeed(draw); load(asked, compare, draw) }} />
          </>
        )}
      </div>
    </div>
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

function Curves({ data, busy, onCompare, onResample }: {
  data: Preliminary; busy: boolean; onCompare: (compare: string[]) => void; onResample: () => void
}) {
  const columns = data.features.map((f) => f.column)
  const all = [...columns, ...data.compare]
  // A series keeps its colour as others are shown or hidden.
  const colourOf = (name: string) => COLOURS[Math.max(0, all.indexOf(name)) % COLOURS.length]
  const [hidden, setHidden] = useKept<string[]>('hidden', [])
  const [normalised, setNormalised] = useKept('normalised', true)
  const [mode, setMode] = useKept<'cases' | 'groups'>('mode', 'cases')
  const [pair, setPair] = useKept('pair', 0)
  // Which non-case each case is paired with: shuffled on asking, kept with the result.
  const [order, setOrder] = useKept<number[] | null>('order', null)
  const [shownData, setShownData] = useKept<Preliminary | null>('shownData', null)
  useEffect(() => {
    if (shownData === data) return                      // back on the page: as it was
    setShownData(data)
    setPair(0)
    setOrder(null)
    setHidden((h) => h.filter((n) => all.includes(n)))
  }, [data])  // eslint-disable-line
  const plotted = all.filter((n) => !hidden.includes(n))
  const pairs = order ? data.pairs.map(([c], i) => [c, data.pairs[order[i]]?.[1] ?? ''] as [string, string])
    : data.pairs
  const [pos, neg] = pairs[pair] ?? ['', '']
  const shuffle = () => {
    const next = data.pairs.map((_, i) => i)
    for (let i = next.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [next[i], next[j]] = [next[j], next[i]]
    }
    setOrder(next)
  }

  // One set of lines per panel - the case, the non-case - on one shared axis.
  const panels = useMemo(() => {
    const side = (group: PreliminarySide, one: string) => plotted.map((name): Line => {
      const ref = data.negatives[name]
      const z = (v: number | null | undefined) =>
        v == null ? null : normalised ? (ref?.std ? (v - (ref.mean ?? 0)) / ref.std : null) : v
      const pts: Point[] = mode === 'cases'
        ? (data.timelines[group][one] ?? []).map((r) => ({ days: r.days, y: z(r[name]), lo: null, hi: null }))
        : (data.curves[group][name] ?? []).map((p: CurvePoint) => normalised
          ? { days: p.days, y: p.z ?? null, lo: p.z25 ?? null, hi: p.z75 ?? null }
          : { days: p.days, y: p.median ?? null, lo: p.q25 ?? null, hi: p.q75 ?? null })
      return { name, colour: colourOf(name), pts }
    })
    return { positive: side('positive', pos), negative: side('negative', neg) }
  }, [data, plotted.join(), normalised, mode, pos, neg])  // eslint-disable-line

  const ys = [...panels.positive, ...panels.negative].flatMap((l) => l.pts.flatMap((p) => [p.y, p.lo, p.hi]))
    .filter((v): v is number => v != null && Number.isFinite(v))
  const domain: [number, number] = ys.length ? [Math.min(...ys), Math.max(...ys)] : [0, 1]
  const toggle = (name: string) => setHidden(hidden.includes(name) ? hidden.filter((n) => n !== name) : [...hidden, name])
  const addable = data.compare_choices.filter((c) => !data.compare.includes(c))

  return (
    <section className={s.card}>
      <div className={s.plotBar}>
        <span className={s.cardTitle}>Before the event</span>
        <div className={s.segment}>
          <button className={mode === 'cases' ? s.segOn : ''} onClick={() => setMode('cases')}
                  title="One case beside one non-case, row by row">Two cases</button>
          <button className={mode === 'groups' ? s.segOn : ''} onClick={() => setMode('groups')}
                  title={`Every case against every non-case: the median per ${data.bin_days}-day bin, quartiles shaded`}>
            Groups</button>
        </div>
        {mode === 'cases' && pairs.length > 0 && (
          <div className={s.stepper}>
            <button disabled={pair === 0} onClick={() => setPair(pair - 1)} aria-label="Previous pair">‹</button>
            <span>pair {pair + 1} of {pairs.length}</span>
            <button disabled={pair >= pairs.length - 1} onClick={() => setPair(pair + 1)}
                    aria-label="Next pair">›</button>
            <button className={s.textBtn} onClick={shuffle}
                    title="Pair each case with another of the same non-cases, at random">Shuffle pairs</button>
          </div>
        )}
        <button className={s.textBtn} onClick={onResample} disabled={busy}
                title={`Draw ${data.groups.negative} other non-cases from the screen sample - the statistics change with them`}>
          {busy ? 'Drawing…' : 'Resample non-cases'}</button>
        <div className={s.segment}>
          <button className={normalised ? s.segOn : ''} onClick={() => setNormalised(true)}
                  title="Each series in the non-cases' standard deviations from their mean: one axis for all">
            Normalised</button>
          <button className={!normalised ? s.segOn : ''} onClick={() => setNormalised(false)}
                  title="The values themselves">Raw</button>
        </div>
      </div>

      <div className={s.seriesBar}>
        {all.map((name) => {
          const score = data.compare.includes(name)
          const off = hidden.includes(name)
          return (
            <span key={name} className={`${s.seriesChip} ${off ? s.seriesOff : ''}`}>
              <button onClick={() => toggle(name)} title={off ? 'Show it' : 'Hide it'}>
                <i style={{ background: off ? 'transparent' : colourOf(name), borderColor: colourOf(name) }} />
                {name}{score && <span className={s.seriesTag}>compared</span>}
              </button>
              {score && (
                <button className={s.seriesRemove} title="Stop comparing with it" aria-label={`Remove ${name}`}
                        onClick={() => onCompare(data.compare.filter((c) => c !== name))}>×</button>
              )}
            </span>
          )
        })}
        {addable.length > 0 && (
          <select className={s.addCompare} value="" disabled={busy}
                  onChange={(e) => e.target.value && onCompare([...data.compare, e.target.value])}>
            <option value="">{busy ? 'Loading…' : '+ Compare with a column'}</option>
            {addable.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        )}
      </div>

      <div className={s.panels}>
        <div className={s.panel}>
          <div className={s.panelHead}>
            <span className={s.panelTitle}>Case</span>
            <span className={s.panelSub}>{mode === 'cases' ? <code>{pos}</code> : `${data.groups.positive} cases`}</span>
          </div>
          <Chart window={data.window} lines={panels.positive} domain={domain} zero={normalised}
                 empty={plotted.length ? undefined : 'nothing shown'} />
        </div>
        <div className={s.panel}>
          <div className={s.panelHead}>
            <span className={s.panelTitle}>Non-case</span>
            <span className={s.panelSub}>{mode === 'cases' ? <code>{neg}</code> : `${data.groups.negative} non-cases`}</span>
          </div>
          <Chart window={data.window} lines={panels.negative} domain={domain} zero={normalised}
                 empty={plotted.length ? undefined : 'nothing shown'} />
        </div>
      </div>
      <div className={s.meta}>{normalised ? 'In the non-cases\' standard deviations from their mean; 0 is their mean.'
        : 'Raw values - series on different scales share one axis.'} Both panels on one axis · lined up on {data.event}.</div>
    </section>
  )
}

const W = 520, H = 250, PAD = { l: 40, r: 10, t: 10, b: 24 }

function Chart({ window, lines, domain, zero, empty }: {
  window: number; lines: Line[]; domain: [number, number]; zero: boolean; empty: string | undefined
}) {
  const [hover, setHover] = useState<number | null>(null)
  if (empty || !lines.some((l) => l.pts.some((p) => p.y != null))) {
    return <div className={s.empty}>{empty ? 'Pick a series to show.' : 'No values here.'}</div>
  }
  const [y0, y1] = domain
  const span = y1 - y0 || 1
  const lo = y0 - span * 0.08, hi = y1 + span * 0.08
  const x = (days: number) => PAD.l + (1 - days / window) * (W - PAD.l - PAD.r)
  const y = (v: number) => PAD.t + (1 - (v - lo) / (hi - lo)) * (H - PAD.t - PAD.b)
  const ticks = [window, Math.round(window / 2), 0]
  const yTicks = [lo + (hi - lo) * 0.1, (lo + hi) / 2, hi - (hi - lo) * 0.1]
  const days = [...new Set(lines.flatMap((l) => l.pts.map((p) => p.days)))].sort((a, b) => b - a)
  const digits = span < 10 ? 2 : 0

  return (
    <div className={s.chartWrap}>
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
          <text x={PAD.l - 6} y={y(v) + 4} className={s.axis} textAnchor="end">{v.toFixed(digits)}</text>
        </g>
      ))}
      {zero && lo < 0 && hi > 0 && (
        <line x1={PAD.l} x2={W - PAD.r} y1={y(0)} y2={y(0)} className={s.zeroLine} />
      )}
      {ticks.map((d) => (
        <text key={d} x={x(d)} y={H - 6} className={s.axis}
              textAnchor={d === 0 ? 'end' : d === window ? 'start' : 'middle'}>{d === 0 ? 'event' : `−${d}d`}</text>
      ))}
      {lines.map((l) => {
        const ok = l.pts.filter((p) => p.y != null)
        const banded = ok.filter((p) => p.lo != null && p.hi != null)
        const area = banded.length > 1
          ? `M${banded.map((p) => `${x(p.days)},${y(p.hi!)}`).join('L')}L${[...banded].reverse()
              .map((p) => `${x(p.days)},${y(p.lo!)}`).join('L')}Z` : ''
        return (
          <g key={l.name}>
            {area && <path d={area} fill={l.colour} opacity={0.08} />}
            <path d={`M${ok.map((p) => `${x(p.days)},${y(p.y!)}`).join('L')}`} fill="none"
                  stroke={l.colour} strokeWidth={1.75} strokeLinejoin="round" />
            {ok.length === 1 && <circle cx={x(ok[0].days)} cy={y(ok[0].y!)} r={3} fill={l.colour} />}
            {hover != null && ok.filter((p) => p.days === hover).map((p, j) => (
              <circle key={j} cx={x(p.days)} cy={y(p.y!)} r={3.5} fill={l.colour} />))}
          </g>
        )
      })}
      {hover != null && (
        <line x1={x(hover)} x2={x(hover)} y1={PAD.t} y2={H - PAD.b} className={s.hoverLine} />
      )}
    </svg>
    {hover != null && (
      // A card beside the hover line - on its left near the right edge.
      <div className={s.tip} style={x(hover) / W > 0.55
        ? { right: `${(1 - x(hover) / W) * 100}%`, marginRight: 10 }
        : { left: `${(x(hover) / W) * 100}%`, marginLeft: 10 }}>
        <div className={s.tipHead}>{hover === 0 ? 'At the event' : `${hover} days before`}</div>
        {lines.map((l) => {
          const p = l.pts.find((q) => q.days === hover)
          return (
            <div key={l.name} className={s.tipRow}>
              <i style={{ background: l.colour }} />
              <span className={s.tipName} title={l.name}>{l.name}</span>
              <span className={s.tipValue}>{p?.y == null ? '–' : p.y.toFixed(3)}</span>
            </div>
          )
        })}
      </div>
    )}
    </div>
  )
}
