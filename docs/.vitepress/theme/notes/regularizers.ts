import resultsCsv from '../../../../experiments/regularizers/results.csv?raw'
import seedsCsv from '../../../../experiments/regularizers/seeds.csv?raw'

export type Row = Record<string, string>

function parse(text: string): Row[] {
  const [header, ...lines] = text.trim().split('\n')
  const keys = header.split(',')
  return lines.map((line) => Object.fromEntries(line.split(',').map((value, i) => [keys[i], value])))
}

export const results = parse(resultsCsv)
export const seeds = parse(seedsCsv)

export const GROUPS: [string, string][] = [
  ['point', 'Point mazes'],
  ['top', 'Puzzles, top view'],
  ['first_person', 'Puzzles, first-person view']
]

const PUZZLES: [string, string][] = [
  ['maze', 'Maze'],
  ['key_door', 'Key-door'],
  ['sokoban', 'Sokoban'],
  ['ice', 'Ice'],
  ['checkpoints', 'Checkpoints']
]

export type Task = { key: string; label: string; group: string; name: string }

export const TASKS: Task[] = [
  { key: 'umaze', label: 'U-maze', group: 'point', name: 'U-maze' },
  { key: 'medium', label: 'Medium', group: 'point', name: 'Medium' },
  { key: 'two_rooms', label: 'Two-Rooms', group: 'point', name: 'Two-Rooms' },
  ...['top', 'first_person'].flatMap((view) =>
    PUZZLES.map(([puzzle, label]) => ({
      key: `${puzzle}_${view}`,
      label,
      group: view,
      name: `${label}, ${view === 'top' ? 'top' : 'first-person'}`
    }))
  )
].filter((task) => results.some((row) => row.task === task.key))

export const tasksIn = (group: string) => TASKS.filter((task) => task.group === group)

export const METHODS: [string, string][] = [
  ['sigreg', 'SIGReg'],
  ['vicreg', 'VICReg'],
  ['svreg', 'SVReg'],
  ['slow_svreg', 'Slow SVReg']
]

export const BASELINE = 'random'
export const HIGHLIGHT = 'slow_svreg'

export const result = (task: string, method: string) =>
  results.find((row) => row.task === task && row.method === method)

export const seedsOf = (task: string, method: string) =>
  seeds.filter((row) => row.task === task && row.method === method)

export const percent = (value: number) => `${Math.round(value * 100)}%`
