/**
 * How a model metric reads. Gini, capture, accuracy and accuracy deviation are
 * rates: a value in percent (0.901 is 90.1%), a change in percentage points - the
 * plain difference of the percents (90.1% - 85.0% is +5.10). Any other metric
 * (an error such as RMSE) keeps its own units.
 */

// The rates, by name: Gini however it is keyed, capture at any share, accuracy and
// its deviation (aida's too).
const RATES = /^(adj_gini|gini|capture.*|(aida_)?gini|(aida_)?accuracy(_deviation)?)$/

/** Whether a metric is a rate - by its registered format, else by its name. */
export const isRate = (name: string, format?: string) => format === 'pct' || RATES.test(name)

/** A rate's value: 0.901 -> "90.1%". */
export const pctOf = (x: number | null | undefined, digits = 1) =>
  x == null || !Number.isFinite(x) ? '–' : `${(x * 100).toFixed(digits)}%`

/** A rate's change in percentage points: 0.0213 -> "+2.13". */
export const points = (x: number | null | undefined, digits = 2) =>
  x == null || !Number.isFinite(x) ? '–' : `${x >= 0 ? '+' : ''}${(x * 100).toFixed(digits)}`

/** A metric's value, in its own way. */
export const metricValue = (name: string, x: number | null | undefined, format?: string) =>
  x == null || !Number.isFinite(x) ? '–' : isRate(name, format) ? pctOf(x) : x.toFixed(4)

/** A metric's change, in its own way: points for a rate, else its units. */
export const metricChange = (name: string, x: number | null | undefined, format?: string) =>
  x == null || !Number.isFinite(x) ? '–'
    : isRate(name, format) ? points(x) : `${x >= 0 ? '+' : ''}${x.toFixed(4)}`
