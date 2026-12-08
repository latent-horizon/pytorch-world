<script setup lang="ts">
import { computed, ref } from 'vue'
import { BASELINE, HIGHLIGHT, METHODS, TASKS, percent, result } from './regularizers'

const level = ref<'hard' | 'easy'>('hard')
const hover = ref<string | null>(null)

const panels = computed(() =>
  TASKS.map(([task, label]) => {
    const floor = Number(result(task, BASELINE)![`success_${level.value}`])
    const bars = METHODS.map(([method, name]) => {
      const row = result(task, method)!
      const key = `success_${level.value}`
      return {
        id: `${task}/${method}`,
        name,
        method,
        value: Number(row[key]),
        low: Number(row[`${key}_low`]),
        high: Number(row[`${key}_high`]),
        n: row[`episodes_${level.value}`]
      }
    })
    return { task, label, floor, bars }
  })
)
</script>

<template>
  <figure class="tw-chart">
    <div class="tw-chart__controls" role="tablist">
      <button
        v-for="option in ['hard', 'easy'] as const"
        :key="option"
        role="tab"
        :aria-selected="level === option"
        :class="{ active: level === option }"
        @click="level = option"
      >
        {{ option }} goals
      </button>
    </div>
    <div v-for="panel in panels" :key="panel.task" class="tw-chart__panel">
      <div class="tw-chart__title">{{ panel.label }}</div>
      <div
        v-for="bar in panel.bars"
        :key="bar.id"
        class="tw-chart__row"
        @mouseenter="hover = bar.id"
        @mouseleave="hover = null"
      >
        <span class="tw-chart__name">{{ bar.name }}</span>
        <span class="tw-chart__track">
          <span
            class="tw-chart__bar"
            :class="{ strong: bar.method === HIGHLIGHT }"
            :style="{ width: `${bar.value * 100}%` }"
          />
          <span class="tw-chart__ci" :style="{ left: `${bar.low * 100}%`, width: `${(bar.high - bar.low) * 100}%` }" />
          <span class="tw-chart__floor" :style="{ left: `${panel.floor * 100}%` }" />
          <span v-if="hover === bar.id" class="tw-chart__tip">
            {{ percent(bar.value) }} · 95% CI {{ percent(bar.low) }}–{{ percent(bar.high) }} · {{ bar.n }} episodes
          </span>
        </span>
        <span class="tw-chart__value">{{ percent(bar.value) }}</span>
      </div>
    </div>
    <figcaption>
      Planning success, 3 seeds × 32 goals pooled. Whiskers: 95% Wilson interval. Dashed line: random actions.
    </figcaption>
  </figure>
</template>
