<script setup lang="ts">
const FIGURES = import.meta.glob('../../../../experiments/manipulation/figures/*.png', {
  eager: true,
  import: 'default'
}) as Record<string, string>

const props = defineProps<{ name: string; alt: string }>()
const url = Object.entries(FIGURES).find(([path]) => path.endsWith(`/${props.name}.png`))?.[1]
</script>

<template>
  <figure class="tw-chart">
    <div class="tw-media">
      <img :src="url" :alt="alt" />
    </div>
    <figcaption><slot /></figcaption>
  </figure>
</template>
