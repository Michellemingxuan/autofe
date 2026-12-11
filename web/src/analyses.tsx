/**
 * The pages of the analyses under Evaluate (agent.analyses on the server), by the
 * page each analysis names. Which a use case runs comes from the workspace; this
 * only says how each is drawn. To add one: register it in src/agent/analyses.py,
 * add its page here.
 */
import type { ReactNode } from 'react'
import type { AnalysisInfo, Workspace } from './types'
import { ComparisonPage } from './components/ComparisonPage'
import { InferencePage } from './components/InferencePage'
import { ResultsPage } from './components/ResultsPage'
import { SegmentsPage } from './components/SegmentsPage'

export const ANALYSIS_PAGES: Record<string, (selected: string | null) => ReactNode> = {
  comparison: () => <ComparisonPage />,
  results: (selected) => <ResultsPage selected={selected} />,
  segments: (selected) => <SegmentsPage selected={selected} />,
  inference: (selected) => <InferencePage selected={selected} />,
}

/** The analyses the workspace runs - before it loads, every page known here. */
export const analysesOf = (w: Workspace | null): AnalysisInfo[] =>
  w?.analyses ?? Object.keys(ANALYSIS_PAGES).map((page) => ({
    name: page, label: page, page, needs: 'evaluation' as const, help: '' }))
