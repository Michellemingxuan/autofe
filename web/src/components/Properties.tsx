import { useState } from 'react'
import s from './Properties.module.css'

/**
 * Which columns a table shows, the way Notion does it: a Properties panel listing the
 * shown and the hidden, each with an eye to switch it, and a hide button on a column's
 * header (hover it). The choice is kept in this browser, per table.
 */

export type Column = { key: string; label: string }

/** The hidden columns of one table, kept under ``storage`` in this browser. */
export function useHidden(storage: string) {
  const [hidden, setHidden] = useState<string[]>(() => {
    try { return JSON.parse(localStorage.getItem(storage) ?? '[]') } catch { return [] }
  })
  const keep = (next: string[]) => {
    setHidden(next)
    try { localStorage.setItem(storage, JSON.stringify(next)) } catch { /* not kept */ }
  }
  const shown = (key: string) => !hidden.includes(key)
  const toggle = (key: string) => keep(shown(key) ? [...hidden, key] : hidden.filter((k) => k !== key))
  return { hidden, shown, toggle, keep }
}

export const Eye = () => (
  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
    <path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7S1 12 1 12z" /><circle cx="12" cy="12" r="3" />
  </svg>
)
export const EyeOff = () => (
  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
    <path d="M17.94 17.94A10.07 10.07 0 0 1 12 19c-7 0-11-7-11-7a18.45 18.45 0 0 1 5.06-5.94" />
    <path d="M9.9 4.24A9.12 9.12 0 0 1 12 5c7 0 11 7 11 7a18.5 18.5 0 0 1-2.16 3.19" />
    <path d="M14.12 14.12a3 3 0 1 1-4.24-4.24" /><line x1="1" y1="1" x2="23" y2="23" />
  </svg>
)

/** The class a header cell takes to show its hide button on hover. */
export const hideable = s.hideable

/** A column header's hide button - shown on hover of a ``hideable`` cell. */
export function HideButton({ label, onHide }: { label: string; onHide: () => void }) {
  return (
    <button className={s.hideColumn} title="Hide this column" aria-label={`Hide ${label}`}
            onClick={(e) => { e.stopPropagation(); onHide() }}><EyeOff /></button>
  )
}

/** The Properties button and its panel: shown and hidden columns, each with an eye. */
export function Properties({ columns, state }: { columns: Column[]; state: ReturnType<typeof useHidden> }) {
  const [open, setOpen] = useState(false)
  const { hidden, shown, toggle, keep } = state
  const nHidden = columns.filter((c) => hidden.includes(c.key)).length
  return (
    <div className={s.props}>
      <button className={`${s.propsBtn} ${open ? s.propsBtnOn : ''}`} onClick={() => setOpen(!open)}
              title="Which columns the table shows">
        Properties{nHidden ? ` · ${nHidden} hidden` : ''}</button>
      {open && (
        <>
          <div className={s.propsShade} onClick={() => setOpen(false)} />
          <div className={s.propsPanel}>
            {(['shown', 'hidden'] as const).map((part) => {
              const list = columns.filter((c) => (part === 'shown') === shown(c.key))
              return (
                <div key={part} className={s.propsPart}>
                  <div className={s.propsHead}>
                    <span>{part === 'shown' ? 'Shown in table' : 'Hidden in table'}</span>
                    {list.length > 0 && (
                      <button onClick={() => keep(part === 'shown' ? columns.map((c) => c.key) : [])}>
                        {part === 'shown' ? 'Hide all' : 'Show all'}</button>
                    )}
                  </div>
                  {list.map((c) => (
                    <button key={c.key} className={s.propsRow} onClick={() => toggle(c.key)}
                            title={part === 'shown' ? 'Hide' : 'Show'}>
                      <span>{c.label}</span>
                      {part === 'shown' ? <Eye /> : <EyeOff />}
                    </button>
                  ))}
                  {!list.length && <div className={s.propsEmpty}>{part === 'shown' ? 'None' : 'No hidden properties'}</div>}
                </div>
              )
            })}
          </div>
        </>
      )}
    </div>
  )
}
