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

export const TASKS: [string, string][] = [
  ['umaze', 'U-maze'],
  ['medium', 'Medium'],
  ['two_rooms', 'Two-Rooms']
]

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
