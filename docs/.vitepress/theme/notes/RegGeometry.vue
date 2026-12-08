<script setup lang="ts">
import { computed, ref } from 'vue'
import { HIGHLIGHT, METHODS, TASKS, result, seedsOf } from './regularizers'

const MEASURES = {
  distance_rho: { label: 'distance ρ', note: 'Spearman ρ between latent cost and shortest path through the maze.', max: 1 },
  position_r2: { label: 'position R²', note: 'How well a linear probe reads the position from the latent.', max: 1 },
  eff_dim: { label: 'effective dim.', note: 'Participation ratio of the latent covariance; low means collapse.', max: 30 }
} as const

type Measure = keyof typeof MEASURES

const measure = ref<Measure>('distance_rho')
const hover = ref<string | null>(null)

const panels = computed(() => {
  const key = measure.value
  const max = MEASURES[key].max
  return TASKS.map(([task, label]) => ({
    task,
    label,
    rows: METHODS.map(([method, name]) => {
      const row = result(task, method)!
      return {
        id: `${task}/${method}`,
        name,
        method,
        mean: Number(row[`${key}_mean`]),
        std: Number(row[`${key}_std`]),
        scale: max,
        points: seedsOf(task, method).map((s) => ({ seed: s.seed, value: Number(s[key]) }))
      }
    })
  }))
})

const format = (value: number) => (measure.value === 'eff_dim' ? value.toFixed(1) : value.toFixed(2))
</script>

<template>
  <figure class="tw-chart">
    <div class="tw-chart__controls" role="tablist">
      <button
        v-for="(spec, key) in MEASURES"
        :key="key"
        role="tab"
        :aria-selected="measure === key"
        :class="{ active: measure === key }"
        @click="measure = key"
      >
        {{ spec.label }}
      </button>
    </div>
    <div v-for="panel in panels" :key="panel.task" class="tw-chart__panel">
      <div class="tw-chart__title">{{ panel.label }}</div>
      <div
        v-for="row in panel.rows"
        :key="row.id"
        class="tw-chart__row"
        @mouseenter="hover = row.id"
        @mouseleave="hover = null"
      >
        <span class="tw-chart__name">{{ row.name }}</span>
        <span class="tw-chart__track">
          <span class="tw-chart__rule" />
          <span
            v-for="point in row.points"
            :key="point.seed"
            class="tw-chart__dot"
            :class="{ strong: row.method === HIGHLIGHT }"
            :style="{ left: `${(point.value / row.scale) * 100}%` }"
          />
          <span
            class="tw-chart__mean"
            :class="{ strong: row.method === HIGHLIGHT }"
            :style="{ left: `${(row.mean / row.scale) * 100}%` }"
          />
          <span v-if="hover === row.id" class="tw-chart__tip">
            seeds {{ row.points.map((p) => format(p.value)).join(', ') }}
          </span>
        </span>
        <span class="tw-chart__value">{{ format(row.mean) }} ± {{ format(row.std) }}</span>
      </div>
    </div>
    <figcaption>
      {{ MEASURES[measure].note }} Dots: seeds. Tick: mean. Axis 0–{{ MEASURES[measure].max }}.
    </figcaption>
  </figure>
</template>
