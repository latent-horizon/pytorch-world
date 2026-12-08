<script setup lang="ts">
import { computed, ref } from 'vue'
import { COLORS, METHODS, percent, tiers } from './golf'

const GROUPS: [string, string][] = [
  ['easy', 'Easy holes · 4 shots'],
  ['medium', 'Medium holes · 6 shots'],
  ['hard', 'Hard holes · 8 shots'],
  ['all', 'All 13 holes']
]

const hover = ref<string | null>(null)

const groups = computed(() =>
  GROUPS.map(([tier, label]) => ({
    tier,
    label,
    bars: METHODS.map(([method, name]) => {
      const row = tiers.find((r) => r.tier === tier && r.method === method)!
      return {
        id: `${tier}/${method}`,
        method,
        name,
        value: Number(row.success_rate),
        low: Number(row.low),
        high: Number(row.high),
        trials: row.trials
      }
    })
  }))
)
</script>

<template>
  <figure class="tw-chart">
    <div class="tw-chart__heading">Success rate</div>
    <div class="tw-legend">
      <span v-for="[method, name] in METHODS" :key="method"><i :style="{ background: COLORS[method] }" />{{ name }}</span>
    </div>
    <div class="tw-bars">
      <template v-for="g in groups" :key="g.tier">
        <span class="tw-bars__group">{{ g.label }}</span>
        <div
          v-for="bar in g.bars"
          :key="bar.id"
          class="tw-bars__row"
          @mouseenter="hover = bar.id"
          @mouseleave="hover = null"
        >
          <span class="tw-bars__name">{{ bar.name }}</span>
          <span class="tw-bars__track">
            <span class="tw-bars__fill" :style="{ width: `${bar.value * 100}%`, background: COLORS[bar.method] }" />
            <span class="tw-bars__ci" :style="{ left: `${bar.low * 100}%`, width: `${(bar.high - bar.low) * 100}%` }" />
          </span>
          <span class="tw-bars__value">{{ percent(bar.value) }}</span>
          <span v-if="hover === bar.id" class="tw-matrix__tip">
            {{ bar.name }} · 95% CI {{ percent(bar.low) }}–{{ percent(bar.high) }} · {{ bar.trials }} trials
          </span>
        </div>
      </template>
    </div>
    <figcaption>
      Share of trials from the tee that hole out within the shot budget, every trial of every hole and seed pooled.
      Whiskers: 95% Wilson interval. Hover a bar for the numbers.
    </figcaption>
  </figure>
</template>
