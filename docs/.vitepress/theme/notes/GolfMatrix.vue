<script setup lang="ts">
import { computed, ref } from 'vue'
import { METHODS, MODELS, TIERS, holesIn, label, percent, result, seedsOf } from './golf'

const MEASURES = {
  holed: {
    label: 'Success rate per hole',
    note: 'Share of trials from the tee that hole out within the shot budget, 3 seeds × 32 trials pooled (random: 32 trials).',
    columns: METHODS
  },
  closest: {
    label: 'Closest approach',
    note: 'Smallest path distance to the cup during a trial, as a share of the tee’s; 0 is holed. Mean over trials.',
    columns: METHODS
  },
  position_r2: {
    label: 'Position R² of the predicted resting point',
    note: 'How well a linear probe reads where the ball stops from the model’s prediction of the frame after a shot, mean of 3 seeds.',
    columns: METHODS.filter(([m]) => MODELS.includes(m))
  }
} as const

type Measure = keyof typeof MEASURES

const props = defineProps<{ measure: Measure }>()
const spec = computed(() => MEASURES[props.measure])
const lower = computed(() => props.measure === 'closest')
const hover = ref<string | null>(null)

function value(hole: string, method: string) {
  const raw = result(hole, method)?.[props.measure === 'position_r2' ? 'position_r2_mean' : props.measure]
  return raw === '' || raw === undefined ? null : Number(raw)
}

function format(v: number) {
  if (props.measure === 'holed') return percent(v)
  return (Math.abs(v) < 0.005 ? 0 : v).toFixed(2)
}

function tip(hole: string, method: string) {
  const row = result(hole, method)!
  if (props.measure === 'holed') {
    const shots = row.shots === '' ? '' : ` · ${Number(row.shots).toFixed(1)} shots when holed`
    return `95% CI ${percent(Number(row.holed_low))}–${percent(Number(row.holed_high))} · ${row.trials} trials${shots}`
  }
  return `seeds ${seedsOf(hole, method)
    .map((s) => format(Number(s[props.measure])))
    .join(', ')}`
}

const groups = computed(() =>
  TIERS.map(([tier, name]) => ({
    tier,
    name,
    rows: holesIn(tier).map((hole) => {
      const cells = spec.value.columns.map(([method]) => ({ method, id: `${hole}/${method}`, value: value(hole, method) }))
      const models = cells.filter((c) => MODELS.includes(c.method) && c.value !== null).map((c) => c.value!)
      const best = lower.value ? Math.min(...models) : Math.max(...models)
      const tied = models.length > 1 && models.every((v) => v === best)
      return { hole, cells: cells.map((c) => ({ ...c, best: !tied && MODELS.includes(c.method) && c.value === best })) }
    })
  })).filter((g) => g.rows.length)
)

const shade = (v: number | null) => {
  const raw = Math.min(Math.max(v ?? 0, 0), 1)
  const t = lower.value ? 1 - raw : raw
  return { background: `color-mix(in srgb, var(--tw-series-1) ${Math.round(t * 85)}%, transparent)`, color: t > 0.55 ? '#fff' : undefined }
}
</script>

<template>
  <figure class="tw-chart">
    <div class="tw-chart__heading">{{ spec.label }}</div>
    <div class="tw-matrix" :style="{ gridTemplateColumns: `minmax(96px, 1.3fr) repeat(${spec.columns.length}, 1fr)` }">
      <span />
      <span v-for="[method, name] in spec.columns" :key="method" class="tw-matrix__head" :class="{ strong: MODELS.includes(method) }">
        {{ name }}
      </span>
      <template v-for="g in groups" :key="g.tier">
        <span class="tw-matrix__group">{{ g.name }}</span>
        <template v-for="row in g.rows" :key="row.hole">
          <span class="tw-matrix__task">{{ label(row.hole) }}</span>
          <span
            v-for="cell in row.cells"
            :key="cell.id"
            class="tw-matrix__cell"
            :class="{ best: cell.best }"
            :style="shade(cell.value)"
            @mouseenter="hover = cell.id"
            @mouseleave="hover = null"
          >
            {{ cell.value === null ? '–' : format(cell.value) }}
            <span v-if="hover === cell.id && cell.value !== null" class="tw-matrix__tip">
              {{ label(row.hole) }} · {{ spec.columns.find((c) => c[0] === cell.method)![1] }} · {{ tip(row.hole, cell.method) }}
            </span>
          </span>
        </template>
      </template>
    </div>
    <figcaption>{{ spec.note }} Bold: the better world model in the row. Hover a cell for {{ measure === 'holed' ? 'its 95% Wilson interval' : 'the seeds' }}.</figcaption>
  </figure>
</template>
