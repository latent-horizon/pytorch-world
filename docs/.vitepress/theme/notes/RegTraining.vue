<script setup lang="ts">
import { computed, ref } from 'vue'
import data from '../../../../experiments/regularizers/figures/training.json'
import { METHODS, TASKS } from './regularizers'

type Losses = Record<string, Record<string, { pred: number[]; reg: number[] }>>

const LOSSES = data as Losses
const COLORS: Record<string, string> = {
  sigreg: 'var(--tw-series-2)',
  vicreg: 'var(--tw-series-3)',
  svreg: 'var(--tw-series-4)',
  slow_svreg: 'var(--tw-series-1)'
}
const KINDS = { pred: 'prediction loss', reg: 'regularizer loss' } as const
const LOG_EVERY = 10
const SMOOTH = 5
const FLOOR = 1e-5
const props = withDefaults(
  defineProps<{ task: string; kind?: keyof typeof KINDS; caption?: boolean; compact?: boolean }>(),
  { kind: 'pred', caption: true, compact: false }
)
const W = props.compact ? 360 : 720
const H = props.compact ? 200 : 300
const M = { top: 12, right: props.compact ? 12 : 92, bottom: 28, left: 48 }
const task = computed(() => props.task)
const kind = computed(() => props.kind)
const hover = ref<number | null>(null)
const current = computed(() => TASKS.find((t) => t.key === task.value)!)

function smooth(values: number[]) {
  return values.map((_, i) => {
    const window = values.slice(Math.max(0, i - SMOOTH + 1), i + 1)
    return window.reduce((a, b) => a + b, 0) / window.length
  })
}

const series = computed(() =>
  METHODS.map(([method, name]) => {
    const raw = LOSSES[task.value][method][kind.value].map((v) => Math.max(v, FLOOR))
    return { method, name, raw, smooth: smooth(raw) }
  })
)

const steps = computed(() => series.value[0].raw.length)
const yRange = computed(() => {
  const all = series.value.flatMap((s) => s.smooth)
  return [Math.floor(Math.log10(Math.min(...all))), Math.ceil(Math.log10(Math.max(...all)))]
})

const x = (i: number) => M.left + (i / (steps.value - 1)) * (W - M.left - M.right)
const y = (v: number) => {
  const [lo, hi] = yRange.value
  return M.top + (1 - (Math.log10(v) - lo) / (hi - lo)) * (H - M.top - M.bottom)
}
const path = (values: number[]) => values.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join('')

const yTicks = computed(() => {
  const [lo, hi] = yRange.value
  return Array.from({ length: hi - lo + 1 }, (_, k) => lo + k)
})
const xTicks = computed(() => {
  const last = (steps.value - 1) * LOG_EVERY
  const every = props.compact ? (last > 2000 ? 2000 : 1000) : last > 2000 ? 1000 : 500
  return Array.from({ length: Math.floor(last / every) + 1 }, (_, k) => k * every)
})

const labels = computed(() => {
  const placed = series.value
    .map((s) => ({ ...s, at: y(s.smooth[s.smooth.length - 1]) }))
    .sort((a, b) => a.at - b.at)
  for (let i = 1; i < placed.length; i++) placed[i].at = Math.max(placed[i].at, placed[i - 1].at + 14)
  return placed
})

function move(event: MouseEvent) {
  const svg = event.currentTarget as SVGSVGElement
  const rect = svg.getBoundingClientRect()
  const px = ((event.clientX - rect.left) / rect.width) * W
  const i = Math.round(((px - M.left) / (W - M.left - M.right)) * (steps.value - 1))
  hover.value = i >= 0 && i < steps.value ? i : null
}

const format = (v: number) => (v < 1e-3 ? v.toExponential(1) : v.toPrecision(3))
const exponent = (k: number) => (k === 0 ? '1' : `10${String(k).replace('-', '⁻').replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+d])}`)
</script>

<template>
  <figure class="tw-chart" :class="{ 'tw-chart--compact': compact }">
    <div v-if="compact" class="tw-chart__title">{{ current.label }}</div>
    <div v-else class="tw-chart__heading">{{ current.name }} · {{ KINDS[kind] }}</div>
    <div class="tw-lines">
      <svg :viewBox="`0 0 ${W} ${H}`" role="img" :aria-label="`${KINDS[kind]} during training`" @mousemove="move" @mouseleave="hover = null">
        <g class="tw-lines__grid">
          <g v-for="k in yTicks" :key="k">
            <line :x1="M.left" :x2="W - M.right" :y1="y(10 ** k)" :y2="y(10 ** k)" />
            <text :x="M.left - 8" :y="y(10 ** k) + 4" text-anchor="end">{{ exponent(k) }}</text>
          </g>
          <text
            v-for="s in xTicks"
            :key="s"
            :x="x(s / LOG_EVERY)"
            :y="H - 8"
            text-anchor="middle"
          >
            {{ s }}
          </text>
        </g>
        <path v-for="s in series" :key="`${s.method}-raw`" :d="path(s.raw)" class="tw-lines__raw" :style="{ stroke: COLORS[s.method] }" />
        <path v-for="s in series" :key="s.method" :d="path(s.smooth)" class="tw-lines__line" :style="{ stroke: COLORS[s.method] }" />
        <text
          v-for="s in compact ? [] : labels"
          :key="`${s.method}-label`"
          :x="W - M.right + 8"
          :y="s.at + 4"
          class="tw-lines__label"
        >
          <tspan :style="{ fill: COLORS[s.method] }">●</tspan> {{ s.name }}
        </text>
        <g v-if="hover !== null">
          <line :x1="x(hover)" :x2="x(hover)" :y1="M.top" :y2="H - M.bottom" class="tw-lines__cross" />
          <circle
            v-for="s in series"
            :key="`${s.method}-dot`"
            :cx="x(hover)"
            :cy="y(s.smooth[hover])"
            r="4"
            class="tw-lines__dot"
            :style="{ fill: COLORS[s.method] }"
          />
        </g>
      </svg>
      <div
        v-if="hover !== null"
        class="tw-lines__tip"
        :style="{ left: `${(x(hover) / W) * 100}%` }"
      >
        <div class="tw-lines__tip-step">step {{ hover * LOG_EVERY }}</div>
        <div v-for="s in series" :key="s.method">
          <span :style="{ color: COLORS[s.method] }">●</span> {{ s.name }} {{ format(s.smooth[hover]) }}
        </div>
      </div>
    </div>
    <figcaption v-if="props.caption">
      {{ KINDS[kind] }} during training, first seed, log scale; a {{ SMOOTH }}-point moving average over the raw trace.
    </figcaption>
  </figure>
</template>
