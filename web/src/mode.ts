/**
 * The mode a use case runs in, as the app reads it from the workspace - the same
 * two modes as src/agent/modes.py, where what they share and where they differ is
 * written out. Pages ask here, not about a setting of their own:
 *
 *   model      the model data's screen sample; features screened against base;
 *              every Setup block, every analysis
 *   no_model   the target cases are all the data; a feature verified by running;
 *              Setup shows the task, the cases and the scope; only Comparison
 */
import type { ModeInfo, SetupBlock, Workspace } from './types'

export const MODEL: ModeInfo = {
  name: 'model', screened: true, rows: 'a screen sample of the model data',
  levels: { L1: 'the model dataset', L2: 'additional data', L3: 'data requests' },
  verifies: "its gains over base clear the run's screening metrics",
}

/** The workspace's mode - the model one until it loads. */
export const modeOf = (w: Workspace | null | undefined): ModeInfo => w?.mode ?? MODEL
/** No model data: the target cases are all the data. */
export const casesOnly = (w: Workspace | null | undefined) => modeOf(w).name === 'no_model'

// ------------------------------------------------------------------ Setup

type Section = { title: string; keys: SetupBlock['key'][] }

/** Each mode's Setup page: its blocks in order, under their section headings, and
 *  any block named for the mode. */
export const SETUP: Record<ModeInfo['name'], { blocks: SetupBlock['key'][]; sections: Section[];
                                                titles: Partial<Record<SetupBlock['key'], string>> }> = {
  // The order the agent meets things: the task, the model materials, extra data
  // and where more may come from - then how features are judged.
  model: {
    blocks: ['task', 'model_folder', 'model', 'shots', 'context', 'folder', 'additional',
             'scope', 'evaluation', 'warehouse', 'cases_folder', 'target_cases'],
    sections: [
      { title: 'Overview', keys: ['task'] },
      { title: 'Model materials', keys: ['model_folder', 'model', 'shots', 'context'] },
      { title: 'Additional materials', keys: ['folder', 'additional', 'scope'] },
      { title: 'Evaluation', keys: ['evaluation', 'warehouse'] },
      { title: 'Inference', keys: ['cases_folder', 'target_cases'] },
    ],
    titles: {},
  },
  // The task, then the target cases - their folder, their rows, and their tables
  // (each beside its sample JSON, in that folder) - and the scope data requests
  // draw on.
  no_model: {
    blocks: ['task', 'cases_folder', 'target_cases', 'additional', 'scope'],
    sections: [
      { title: 'Overview', keys: ['task'] },
      { title: 'The cases', keys: ['cases_folder', 'target_cases', 'additional'] },
      { title: 'Data requests', keys: ['scope'] },
    ],
    titles: { additional: "The cases' tables" },
  },
}
