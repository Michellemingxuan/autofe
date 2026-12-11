import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import { api, usePolled } from '../api'
import type { CurvePoint, PluginEntry, Preliminary, PreliminarySide } from '../types'
import { pct, signed } from './EvalPanel'
import s from './ComparisonPage.module.css'

const BINS = [7, 14, 30, 60, 90]
const WINDOWS = [30, 90, 120, 180, 365]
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

export function ComparisonPage() {
  const [pool] = usePolled(api.features, [], 10000)
  const [plugins] = usePolled(api.plugins, [], 60000)
  const [query, setQuery] = useKept('query', '')
  const [bin, setBin] = useKept('bin', 30)
  const [reach, setReach] = useKept('reach', 120)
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
  const stats = plugins?.statistics ?? []
  // Every feature of the pool, from the start - and those that reach it later, on asking.
  const fresh = features.filter((f) => !asked.includes(f.key)).map((f) => f.key)
  useEffect(() => {
    if (!data && !busy && !error && features.length) load(features.map((f) => f.key))
  }, [features.length])  // eslint-disable-line
  // The features the curves draw, ticked in the table: at first the one that separates best.
  const [selected, setSelected] = useKept<string[]>('selected', [])
  useEffect(() => {
    if (!data) return
    const columns = data.features.map((f) => f.column)
    const kept = selected.filter((c) => columns.includes(c))
    if (kept.length) return kept.length !== selected.length ? setSelected(kept) : undefined
    const best = [...columns].sort((a, b) =>
      (num(data.stats[b]?.separation) ?? -1) - (num(data.stats[a]?.separation) ?? -1))[0]
    setSelected(best ? [best] : [])
  }, [data])  // eslint-disable-line
  const descriptions = Object.fromEntries((data?.features ?? []).map((f) =>
    [f.column, features.find((p) => p.key === f.key)?.description ?? '']))

  return (
    <div className={s.page}>
      <header className={s.header}>
        <div className={s.headText}>
          <span className={`eyebrow ${s.eyebrow}`}>Step 4 · Evaluate</span>
          <h1 className={s.title}>Comparison</h1>
        </div>
        <div className={s.controls}>
          <label>Bin
            <BinInput value={bin} most={reach} onChange={setBin} />
            days
          </label>
          <label>Window
            <select value={reach} onChange={(e) => {
              const w = Number(e.target.value)
              if (bin > w) setBin(w)              // a bin no longer than the window
              setReach(w)
            }}>
              {WINDOWS.map((w) => <option key={w} value={w}>{w} days</option>)}
            </select>
          </label>
        </div>
      </header>
      <div className={s.body}>
        {!features.length && <div className={s.empty}>No verified feature yet - run a direction first.</div>}
        {features.length > 0 && !data && busy && (
          <div className={s.empty}>Computing {features.length} features on the cases… kept once computed.</div>
        )}
        {error && <div className={s.error}>{error}</div>}
        {data && (
          <>
            {data.notes.map((n) => <div key={n} className={s.note}>{n}</div>)}
            <StatsTable data={data} stats={stats} descriptions={descriptions} query={query} setQuery={setQuery}
                        selected={selected} setSelected={setSelected} busy={busy}
                        fresh={fresh.length} onFresh={() => load([...asked, ...fresh])} />
            <Curves data={data} busy={busy} selected={selected} onCompare={(cmp) => load(asked, cmp)}
                    onResample={() => { const draw = seed + 1; setSeed(draw); load(asked, compare, draw) }} />
          </>
        )}
      </div>
    </div>
  )
}

/** Days per bin, typed - applied on Enter or leaving the box, between 1 and the
 *  window; the usual ones offered as suggestions. */
function BinInput({ value, most, onChange }: { value: number; most: number; onChange: (v: number) => void }) {
  const [draft, setDraft] = useState(String(value))
  useEffect(() => setDraft(String(value)), [value])
  const apply = () => {
    const n = Math.round(Number(draft))
    if (!Number.isFinite(n) || n < 1) return setDraft(String(value))
    const v = Math.min(n, most)
    setDraft(String(v))
    if (v !== value) onChange(v)
  }
  return (
    <>
      <input className={s.binInput} type="number" min={1} max={most} value={draft} list="prelim-bins"
             onChange={(e) => setDraft(e.target.value)} onBlur={apply}
             onKeyDown={(e) => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur() }} />
      <datalist id="prelim-bins">
        {BINS.filter((b) => b <= most).map((b) => <option key={b} value={b} />)}
      </datalist>
    </>
  )
}

const num = (v: number | string | null | undefined) => (typeof v === 'number' ? v : null)
const REACT_TIP = 'The threshold that separates the groups best, on the side the separation found - '
  + 'where the share of positives past it most exceeds the share of negatives. The share of each '
  + 'group past it is how many of its cases the feature reacts for.'

function StatsTable({ data, stats, descriptions, query, setQuery, selected, setSelected, busy, fresh, onFresh }: {
  data: Preliminary; stats: PluginEntry[]; descriptions: Record<string, string>
  query: string; setQuery: (q: string) => void
  selected: string[]; setSelected: (s: string[]) => void
  busy: boolean; fresh: number; onFresh: () => void
}) {
  const q = query.trim().toLowerCase()
  // Sorted by a column - the name, a statistic, the reacting shares, missing; compared
  // columns stay below the features.
  const [sort, setSort] = useKept<{ key: string; desc: boolean }>('sort', { key: 'separation', desc: true })
  const value = (c: string): number | string => {
    if (sort.key === 'name') return c
    const v = num(data.stats[c]?.[sort.key])
    return v == null || !Number.isFinite(v) ? -Infinity : v
  }
  const features = data.features.map((f) => f.column)
    .filter((c) => !q || `${c} ${descriptions[c] ?? ''}`.toLowerCase().includes(q))
    .sort((a, b) => {
      const x = value(a), y = value(b)
      const order = x < y ? -1 : x > y ? 1 : 0
      return sort.desc ? -order : order
    })
  // A plain function, not a component: a component made inside the render would be a
  // new one on every refresh, and the header would be rebuilt under the pointer.
  const sortHead = (k: string, label: string, hint?: string, right = true) => (
    <th key={k} className={right ? s.num : ''} title={hint}>
      <button className={`${s.sortBtn} ${sort.key === k ? s.sorted : ''}`}
              onClick={() => setSort({ key: k, desc: sort.key === k ? !sort.desc : k !== 'name' })}>
        {label}{sort.key === k ? (sort.desc ? ' ↓' : ' ↑') : ''}
      </button>
    </th>
  )
  const series = [...features, ...data.compare]
  const all = features.length > 0 && features.every((c) => selected.includes(c))
  const some = features.some((c) => selected.includes(c))
  const tick = (c: string) => setSelected(selected.includes(c) ? selected.filter((x) => x !== c) : [...selected, c])
  // The two reaction shares follow the separation; at the end when no separation is shown.
  const at = stats.findIndex((x) => x.name === 'separation')
  const split = at < 0 ? stats.length : at + 1
  const reactHeads = (
    <>
      {sortHead('react_pos', 'Positives reacting', REACT_TIP)}
      {sortHead('react_neg', 'Negatives reacting', REACT_TIP)}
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
        <span className={s.cardTitle}>Positive vs negative
          <span className={s.titleMeta}>{data.groups.positive} cases · {data.groups.negative} non-cases</span></span>
        <span className={s.meta}>tick features to draw them below · each case and non-case at its last row · reacting: past the threshold that separates the groups best · {stats.length} statistics
          {stats.some((x) => x.source !== 'built-in') ? ' · some from the use case\'s plugins' : ''}</span>
      </div>
      <div className={s.tableTools}>
        <input className={s.search} placeholder="Filter by name or description"
               value={query} onChange={(e) => setQuery(e.target.value)} />
        <span className={s.meta}>{selected.length} of {data.features.length} drawn</span>
        {fresh > 0 && (
          <button className={s.textBtn} disabled={busy} onClick={onFresh}>
            {busy ? 'Computing…' : `Add ${fresh} new feature${fresh === 1 ? '' : 's'}`}</button>
        )}
      </div>
      <div className={s.statsScroll}>
      <table className={s.table}>
        <thead>
          <tr>
            <th className={s.pickBox}>
              <input type="checkbox" checked={all} title={all ? 'Draw none of these' : 'Draw every one shown'}
                     ref={(el) => { if (el) el.indeterminate = some && !all }}
                     onChange={() => setSelected(all ? selected.filter((c) => !features.includes(c))
                                                     : [...new Set([...selected, ...features])])} />
            </th>
            {sortHead('name', 'Series', undefined, false)}
            {stats.map((st, i) => (
              <Fragment key={st.name}>
                {sortHead(st.name, st.label,
                          [st.help, st.source !== 'built-in' ? `from ${st.source}` : ''].filter(Boolean).join(' · '))}
                {i + 1 === split && reactHeads}
              </Fragment>
            ))}
            {split === 0 && reactHeads}
            {sortHead('missing_pos', 'Missing pos / neg', "Sorted by the cases' share missing")}
          </tr>
        </thead>
        <tbody>
          {series.map((name) => {
            const row = data.stats[name] ?? {}
            return (
              <tr key={name} className={`${selected.includes(name) ? s.pickOn : ''} ${
                    data.compare.includes(name) ? '' : s.pickable}`}
                  onClick={() => !data.compare.includes(name) && tick(name)}>
                <td className={s.pickBox}>
                  {!data.compare.includes(name) && (
                    <input type="checkbox" checked={selected.includes(name)} onChange={() => tick(name)}
                           onClick={(e) => e.stopPropagation()} />
                  )}
                </td>
                <td className={s.seriesTd}>
                  <div className={s.seriesCell}>
                    <code>{name}</code>{data.compare.includes(name) && <span className={s.tag}>compared</span>}
                    {descriptions[name] && <span className={s.pickDesc} title={descriptions[name]}>{descriptions[name]}</span>}
                  </div>
                </td>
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
      </div>
    </section>
  )
}

type Point = { days: number; y: number | null; lo: number | null; hi: number | null }
type Line = { name: string; colour: string; pts: Point[] }

function Curves({ data, busy, selected, onCompare, onResample }: {
  data: Preliminary; busy: boolean; selected: string[]
  onCompare: (compare: string[]) => void; onResample: () => void
}) {
  // The features ticked in the table, in the table's order, then the compared columns.
  const columns = data.features.map((f) => f.column).filter((c) => selected.includes(c))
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
  // No non-cases (a no-model use case whose file has no target): step through the cases.
  const pairs = !data.pairs.length ? Object.keys(data.timelines.positive).map((c) => [c, ''] as [string, string])
    : order ? data.pairs.map(([c], i) => [c, data.pairs[order[i]]?.[1] ?? ''] as [string, string])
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
            <span>{data.groups.negative ? 'pair' : 'case'} {pair + 1} of {pairs.length}</span>
            <button disabled={pair >= pairs.length - 1} onClick={() => setPair(pair + 1)}
                    aria-label="Next pair">›</button>
            {data.groups.negative > 0 && (
              <button className={s.textBtn} onClick={shuffle}
                      title="Pair each case with another of the same non-cases, at random">Shuffle pairs</button>
            )}
          </div>
        )}
        {data.groups.negative > 0 && (
          <button className={s.textBtn} onClick={onResample} disabled={busy}
                  title={`Draw ${data.groups.negative} other non-cases - the statistics change with them`}>
            {busy ? 'Drawing…' : 'Resample non-cases'}</button>
        )}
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
        {data.groups.negative > 0 && (
        <div className={s.panel}>
          <div className={s.panelHead}>
            <span className={s.panelTitle}>Non-case</span>
            <span className={s.panelSub}>{mode === 'cases' ? <code>{neg}</code> : `${data.groups.negative} non-cases`}</span>
          </div>
          <Chart window={data.window} lines={panels.negative} domain={domain} zero={normalised}
                 empty={plotted.length ? undefined : 'nothing shown'} />
        </div>
        )}
      </div>
      <div className={s.meta}>{normalised ? `In the ${data.groups.negative ? 'non-cases\'' : 'cases\''} standard deviations from their mean; 0 is their mean.`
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
    return <div className={s.empty}>{empty ? 'Tick features in the table above to draw them.' : 'No values here.'}</div>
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
