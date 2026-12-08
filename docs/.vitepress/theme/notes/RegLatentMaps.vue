<script setup lang="ts">
import { computed, nextTick, onMounted, ref, watch } from 'vue'
import data from '../../../../experiments/regularizers/figures/latent_maps.json'
import mazeMedium from '../../../../experiments/regularizers/figures/maze_medium.png'
import mazeTwoRooms from '../../../../experiments/regularizers/figures/maze_two_rooms.png'
import mazeUmaze from '../../../../experiments/regularizers/figures/maze_umaze.png'
import { METHODS, TASKS } from './regularizers'

type TaskMap = {
  name: string
  points: [number, number][]
  distance: number[]
  maps: Record<string, { pcs: [number, number][]; rho: number; eff_dim: number }>
}

const MAPS = data as Record<string, TaskMap>
const BACKGROUNDS: Record<string, string> = { umaze: mazeUmaze, medium: mazeMedium, two_rooms: mazeTwoRooms }
const INFERNO = ['#000004', '#160b39', '#420a68', '#6a176e', '#932667', '#bc3754', '#dd513a', '#f37819', '#fca50a', '#f6d746']
const RADIUS = 0.08
const PAD = 0.06

const task = ref('medium')
const selected = ref<Set<number> | null>(null)
const canvases = ref<HTMLCanvasElement[]>([])
let background: HTMLImageElement | null = null

const current = computed(() => MAPS[task.value])
const best = computed(() => METHODS.reduce((a, b) => (current.value.maps[b[0]].rho > current.value.maps[a[0]].rho ? b : a))[0])
const panels = computed(() => [
  { key: 'maze', label: 'state', note: ['position', 'in the scene'] },
  ...METHODS.map(([key, label]) => ({
    key,
    label,
    note: [`ρ ${current.value.maps[key].rho.toFixed(2)}`, `eff. dim ${current.value.maps[key].eff_dim.toFixed(1)}`]
  }))
])

function color(t: number) {
  const x = Math.min(Math.max(t, 0), 1) * (INFERNO.length - 1)
  return INFERNO[Math.round(x)]
}

function coords(key: string): [number, number][] {
  if (key === 'maze') return current.value.points
  return current.value.maps[key].pcs.map(([x, y]) => [(x + 1) / 2, (1 - y) / 2])
}

function draw() {
  const ratio = window.devicePixelRatio || 1
  panels.value.forEach((panel, i) => {
    const canvas = canvases.value[i]
    if (!canvas) return
    const size = canvas.clientWidth
    canvas.width = size * ratio
    canvas.height = size * ratio
    const ctx = canvas.getContext('2d')!
    ctx.scale(ratio, ratio)
    ctx.clearRect(0, 0, size, size)
    const inner = size * (1 - 2 * PAD)
    const at = ([x, y]: [number, number]) => [size * PAD + x * inner, size * PAD + y * inner]
    if (panel.key === 'maze' && background?.complete) {
      ctx.imageSmoothingEnabled = false
      ctx.globalAlpha = 0.9
      ctx.drawImage(background, size * PAD, size * PAD, inner, inner)
      ctx.globalAlpha = 1
    }
    const xy = coords(panel.key)
    const chosen = selected.value
    const order = chosen ? [...xy.keys()].sort((a, b) => Number(chosen.has(a)) - Number(chosen.has(b))) : [...xy.keys()]
    for (const j of order) {
      const [px, py] = at(xy[j])
      const on = !chosen || chosen.has(j)
      ctx.globalAlpha = on ? 0.9 : 0.08
      ctx.fillStyle = color(current.value.distance[j])
      ctx.beginPath()
      ctx.arc(px, py, on && chosen ? 2.2 : 1.5, 0, 2 * Math.PI)
      ctx.fill()
    }
    ctx.globalAlpha = 1
  })
}

function brush(event: MouseEvent, key: string) {
  const canvas = event.currentTarget as HTMLCanvasElement
  const rect = canvas.getBoundingClientRect()
  const x = ((event.clientX - rect.left) / rect.width - PAD) / (1 - 2 * PAD)
  const y = ((event.clientY - rect.top) / rect.height - PAD) / (1 - 2 * PAD)
  const near = new Set<number>()
  coords(key).forEach(([px, py], j) => {
    if (Math.hypot(px - x, py - y) < RADIUS) near.add(j)
  })
  selected.value = near.size ? near : null
}

function loadBackground() {
  background ??= new Image()
  background.onload = draw
  background.src = BACKGROUNDS[task.value]
}

watch(task, () => {
  selected.value = null
  loadBackground()
  nextTick(draw)
})
watch(selected, draw)
onMounted(() => {
  loadBackground()
  draw()
  window.addEventListener('resize', draw)
})
</script>

<template>
  <figure class="tw-chart">
    <div class="tw-chart__controls" role="tablist">
      <button
        v-for="[key, label] in TASKS"
        :key="key"
        role="tab"
        :aria-selected="task === key"
        :class="{ active: task === key }"
        @click="task = key"
      >
        {{ label }}
      </button>
    </div>
    <div class="tw-maps">
      <div v-for="panel in panels" :key="panel.key" class="tw-maps__panel" :class="{ best: panel.key === best }">
        <div class="tw-maps__label">{{ panel.label }}</div>
        <canvas
          ref="canvases"
          class="tw-maps__canvas"
          @mousemove="brush($event, panel.key)"
          @mouseleave="selected = null"
        />
        <div v-for="line in panel.note" :key="line" class="tw-maps__note">{{ line }}</div>
      </div>
    </div>
    <div class="tw-maps__legend">
      <span>near the top-left corner</span>
      <span class="tw-maps__ramp" />
      <span>far, along the path</span>
    </div>
    <figcaption>
      1500 states, first seed. Each latent is projected on its two leading principal components and colored by the
      shortest-path distance from the top-left corner. Hover any panel to highlight the same states in all of them.
    </figcaption>
  </figure>
</template>
