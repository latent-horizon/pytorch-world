<script setup lang="ts">
const FIGURES = import.meta.glob('../../../../experiments/minigolf/figures/*.{png,webp}', {
  eager: true,
  import: 'default'
}) as Record<string, string>

const props = defineProps<{ name: string; alt: string; replay?: boolean }>()
const src = Object.entries(FIGURES).find(([path]) => path.split('/').pop()!.startsWith(`${props.name}.`))?.[1]
</script>

<template>
  <figure :class="replay ? 'tw-replay' : 'tw-chart'">
    <img :src="src" :alt="alt" />
    <figcaption><slot /></figcaption>
  </figure>
</template>
