<script setup lang="ts">
import { computed, ref } from 'vue'
import { BASELINE, GROUPS, HIGHLIGHT, METHODS, percent, result, seedsOf, tasksIn } from './regularizers'

const MEASURES = {
  success_hard: { label: 'Hard-goal success', note: 'Planning success on hard goals, 3 seeds × 32 goals pooled.', success: true },
  success_easy: { label: 'Easy-goal success', note: 'Planning success on easy goals, 3 seeds × 32 goals pooled.', success: true },
  distance_rho: { label: 'Distance fidelity ρ', note: 'Spearman ρ between the planning cost (from 3 frames of context) and the shortest path, mean of 3 seeds.', success: false },
  position_r2: { label: 'Position R²', note: 'How well a linear probe reads the agent position from the model’s prediction given 3 frames, mean of 3 seeds.', success: false },
  eff_dim: { label: 'Effective dimension', note: 'Participation ratio of the latent covariance, mean of 3 seeds; low means collapse.', success: false }
} as const

type Measure = keyof typeof MEASURES

const props = defineProps<{ measure: Measure }>()
const spec = computed(() => MEASURES[props.measure])
const hover = ref<string | null>(null)

const columns = computed(() => (spec.value.success ? [...METHODS, [BASELINE, 'Random'] as [string, string]] : METHODS))

function value(task: string, method: string) {
  const row = result(task, method)
  if (!row) return null
  const raw = row[spec.value.success ? props.measure : `${props.measure}_mean`]
  return raw === '' || raw === undefined ? null : Number(raw)
}

const scale = computed(() => {
  if (props.measure !== 'eff_dim') return 1
  return Math.max(...GROUPS.flatMap(([g]) => tasksIn(g)).flatMap((t) => METHODS.map(([m]) => value(t.key, m) ?? 0)))
})

function tip(task: string, method: string) {
  const row = result(task, method)!
  if (spec.value.success) {
    const key = props.measure
    return `95% CI ${percent(Number(row[`${key}_low`]))}–${percent(Number(row[`${key}_high`]))} · ${row[`episodes_${key.split('_')[1]}`]} episodes`
  }
  return `seeds ${seedsOf(task, method)
    .map((s) => format(Number(s[props.measure])))
    .join(', ')}`
}

function format(v: number) {
  if (spec.value.success) return percent(v)
  const digits = props.measure === 'eff_dim' ? 1 : 2
  return (Math.abs(v) < 0.5 * 10 ** -digits ? 0 : v).toFixed(digits)
}

const groups = computed(() =>
  GROUPS.map(([group, label]) => ({
    group,
    label,
    rows: tasksIn(group).map((task) => {
      const cells = columns.value.map(([method]) => ({ method, id: `${task.key}/${method}`, value: value(task.key, method) }))
      const values = cells.filter((c) => c.method !== BASELINE).map((c) => c.value ?? -Infinity)
      const best = Math.max(...values)
      const tied = values.every((v) => v === best)
      return { task, cells: cells.map((c) => ({ ...c, best: !tied && c.method !== BASELINE && c.value === best })) }
    })
  })).filter((g) => g.rows.length)
)

const shade = (v: number | null) => {
  const t = Math.min(Math.max((v ?? 0) / scale.value, 0), 1)
  return { background: `color-mix(in srgb, var(--tw-series-1) ${Math.round(t * 85)}%, transparent)`, color: t > 0.55 ? '#fff' : undefined }
}
</script>

<template>
  <figure class="tw-chart">
    <div class="tw-chart__heading">{{ spec.label }}</div>
    <div class="tw-matrix" :style="{ gridTemplateColumns: `minmax(96px, 1.3fr) repeat(${columns.length}, 1fr)` }">
      <span />
      <span v-for="[method, name] in columns" :key="method" class="tw-matrix__head" :class="{ strong: method === HIGHLIGHT }">
        {{ name }}
      </span>
      <template v-for="g in groups" :key="g.group">
        <span class="tw-matrix__group">{{ g.label }}</span>
        <template v-for="row in g.rows" :key="row.task.key">
          <span class="tw-matrix__task">{{ row.task.label }}</span>
          <span
            v-for="cell in row.cells"
            :key="cell.id"
            class="tw-matrix__cell"
            :class="{ best: cell.best, baseline: cell.method === BASELINE }"
            :style="cell.method === BASELINE ? undefined : shade(cell.value)"
            @mouseenter="hover = cell.id"
            @mouseleave="hover = null"
          >
            {{ cell.value === null ? '–' : format(cell.value) }}
            <span v-if="hover === cell.id && cell.value !== null" class="tw-matrix__tip">
              {{ row.task.name }} · {{ columns.find((c) => c[0] === cell.method)![1] }} · {{ tip(row.task.key, cell.method) }}
            </span>
          </span>
        </template>
      </template>
    </div>
    <figcaption>{{ spec.note }} Bold: best regularizer in the row. Hover a cell for {{ spec.success ? 'its 95% Wilson interval' : 'the seeds' }}.</figcaption>
  </figure>
</template>
