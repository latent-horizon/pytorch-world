import resultsCsv from '../../../../experiments/minigolf/results.csv?raw'
import seedsCsv from '../../../../experiments/minigolf/seeds.csv?raw'
import tiersCsv from '../../../../experiments/minigolf/tiers.csv?raw'

export type Row = Record<string, string>

function parse(text: string): Row[] {
  const [header, ...lines] = text.trim().split('\n')
  const keys = header.split(',')
  return lines.map((line) => Object.fromEntries(line.split(',').map((value, i) => [keys[i], value])))
}

export const results = parse(resultsCsv)
export const seeds = parse(seedsCsv)
export const tiers = parse(tiersCsv)

export const TIERS: [string, string][] = [
  ['easy', 'Easy · 4 shots'],
  ['medium', 'Medium · 6 shots'],
  ['hard', 'Hard · 8 shots']
]

export const METHODS: [string, string][] = [
  ['random', 'Random'],
  ['sim_line', 'Sim · line'],
  ['sim_path', 'Sim · path'],
  ['sim_latent', 'Sim · SIGReg cost'],
  ['sigreg', 'SIGReg'],
  ['slow_svreg', 'Slow SVReg']
]

export const MODELS = ['sigreg', 'slow_svreg']

export const holesIn = (tier: string) => [...new Set(results.filter((r) => r.tier === tier).map((r) => r.hole))]

export const result = (hole: string, method: string) => results.find((r) => r.hole === hole && r.method === method)

export const seedsOf = (hole: string, method: string) => seeds.filter((r) => r.hole === hole && r.method === method)

export const label = (hole: string) => hole[0].toUpperCase() + hole.slice(1)

export const percent = (value: number) => `${Math.round(value * 100)}%`

export const COLORS: Record<string, string> = {
  random: 'var(--vp-c-text-3)',
  sim_line: 'var(--tw-series-4)',
  sim_path: 'var(--tw-series-3)',
  sim_latent: 'color-mix(in srgb, var(--tw-series-1) 40%, var(--vp-c-bg))',
  sigreg: 'var(--tw-series-1)',
  slow_svreg: 'var(--tw-series-2)'
}
