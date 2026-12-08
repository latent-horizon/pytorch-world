<script setup lang="ts">
import { computed, ref } from 'vue'
import { GROUPS, METHODS, TASKS, percent, result } from './regularizers'

const COLORS: Record<string, string> = {
  sigreg: 'var(--tw-series-2)',
  vicreg: 'var(--tw-series-3)',
  svreg: 'var(--tw-series-4)',
  slow_svreg: 'var(--tw-series-1)'
}
const SHAPES: Record<string, string> = { point: 'circle', top: 'square', first_person: 'triangle' }
const W = 720
const H = 360
const M = { top: 12, right: 16, bottom: 40, left: 48 }

const AXES = {
  distance_rho: { label: 'distance fidelity ρ', short: 'ρ' },
  position_r2: { label: 'position R²', short: 'R²' }
} as const
const LEVELS = { hard: 'hard-goal success', easy: 'easy-goal success' } as const

const props = withDefaults(defineProps<{ measure?: keyof typeof AXES; level?: keyof typeof LEVELS }>(), {
  measure: 'distance_rho',
  level: 'hard'
})
const hover = ref<string | null>(null)

const points = computed(() =>
  TASKS.flatMap((task) =>
    METHODS.map(([method, name]) => {
      const row = result(task.key, method)!
      return {
        id: `${task.key}/${method}`,
        task,
        method,
        name,
        rho: Number(row[`${props.measure}_mean`]),
        success: Number(row[`success_${props.level}`])
      }
    })
  )
)

const xMin = computed(() => Math.min(0, Math.floor(Math.min(...points.value.map((p) => p.rho)) * 5) / 5))
const x = (v: number) => M.left + ((v - xMin.value) / (1 - xMin.value)) * (W - M.left - M.right)
const y = (v: number) => M.top + (1 - v) * (H - M.top - M.bottom)
const xTicks = computed(() => Array.from({ length: Math.round((1 - xMin.value) * 5) + 1 }, (_, k) => xMin.value + k / 5))
const yTicks = [0, 0.25, 0.5, 0.75, 1]

function ranks(values: number[]) {
  const order = values.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0])
  const out = new Array(values.length)
  for (let i = 0; i < order.length; ) {
    let j = i
    while (j + 1 < order.length && order[j + 1][0] === order[i][0]) j++
    for (let k = i; k <= j; k++) out[order[k][1]] = (i + j) / 2
    i = j + 1
  }
  return out as number[]
}

const correlation = computed(() => {
  const a = ranks(points.value.map((p) => p.rho))
  const b = ranks(points.value.map((p) => p.success))
  const mean = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length
  const [ma, mb] = [mean(a), mean(b)]
  const cov = a.reduce((s, v, i) => s + (v - ma) * (b[i] - mb), 0)
  const va = a.reduce((s, v) => s + (v - ma) ** 2, 0)
  const vb = b.reduce((s, v) => s + (v - mb) ** 2, 0)
  return cov / Math.sqrt(va * vb)
})

function marker(shape: string, cx: number, cy: number) {
  const r = 5.5
  if (shape === 'square') return `M${cx - r},${cy - r}h${2 * r}v${2 * r}h${-2 * r}Z`
  if (shape === 'triangle') return `M${cx},${cy - r - 1}L${cx + r + 1},${cy + r}L${cx - r - 1},${cy + r}Z`
  return `M${cx - r},${cy}a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0`
}

const active = computed(() => points.value.find((p) => p.id === hover.value))
</script>

<template>
  <figure class="tw-chart">
    <div class="tw-chart__heading">{{ AXES[measure].label }} against {{ LEVELS[level] }}</div>
    <div class="tw-legend">
      <span v-for="[method, name] in METHODS" :key="method"><i :style="{ background: COLORS[method] }" />{{ name }}</span>
      <span v-for="[group, label] in GROUPS" :key="group">
        <svg width="14" height="14" viewBox="0 0 14 14"><path :d="marker(SHAPES[group], 7, 7)" class="tw-scatter__key" /></svg>
        {{ label }}
      </span>
    </div>
    <div class="tw-lines">
      <svg :viewBox="`0 0 ${W} ${H}`" role="img" :aria-label="`${AXES[measure].label} against ${LEVELS[level]}`">
        <g class="tw-lines__grid">
          <g v-for="t in yTicks" :key="`y${t}`">
            <line :x1="M.left" :x2="W - M.right" :y1="y(t)" :y2="y(t)" />
            <text :x="M.left - 8" :y="y(t) + 4" text-anchor="end">{{ percent(t) }}</text>
          </g>
          <text v-for="t in xTicks" :key="`x${t}`" :x="x(t)" :y="H - 22" text-anchor="middle">{{ t.toFixed(1) }}</text>
          <text :x="(M.left + W - M.right) / 2" :y="H - 4" text-anchor="middle">{{ AXES[measure].label }}</text>
        </g>
        <path
          v-for="p in points"
          :key="p.id"
          :d="marker(SHAPES[p.task.group], x(p.rho), y(p.success))"
          class="tw-scatter__mark"
          :class="{ dim: hover && hover !== p.id }"
          :style="{ fill: COLORS[p.method] }"
          @mouseenter="hover = p.id"
          @mouseleave="hover = null"
        />
      </svg>
      <div
        v-if="active"
        class="tw-lines__tip"
        :style="{ left: `${(x(active.rho) / W) * 100}%`, top: `${(y(active.success) / H) * 100}%` }"
      >
        <div class="tw-lines__tip-step">{{ active.task.name }}</div>
        <div><span :style="{ color: COLORS[active.method] }">●</span> {{ active.name }}</div>
        <div>{{ AXES[measure].short }} {{ active.rho.toFixed(2) }} · success {{ percent(active.success) }}</div>
      </div>
    </div>
    <figcaption>
      One mark per task and regularizer: mean {{ AXES[measure].short }} over 3 seeds against pooled {{ LEVELS[level] }}.
      <template v-if="Number.isFinite(correlation)">
        Spearman correlation across all {{ points.length }} marks: {{ correlation.toFixed(2) }}.
      </template>
    </figcaption>
  </figure>
</template>
