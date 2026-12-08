<script setup lang="ts">
const FIGURES = import.meta.glob('../../../../experiments/minigolf/figures/*.{png,webp,gif}', {
  eager: true,
  import: 'default'
}) as Record<string, string>

const props = defineProps<{ name: string; alt: string; replay?: boolean }>()
const files = Object.entries(FIGURES)
  .map(([path, url]) => ({ file: path.split('/').pop()!, url }))
  .filter(({ file }) => file.slice(0, file.lastIndexOf('.')) === props.name)
  .map(({ file, url }) => ({ file, url, format: file.slice(file.lastIndexOf('.') + 1) }))
  .sort((a, b) => a.format.localeCompare(b.format))
const shown = files.find(({ format }) => format !== 'gif') ?? files[0]
</script>

<template>
  <figure :class="replay ? 'tw-replay' : 'tw-chart'">
    <img :src="shown?.url" :alt="alt" />
    <figcaption>
      <slot />
      <span class="tw-downloads">
        Download
        <a v-for="f in files" :key="f.file" :href="f.url" :download="f.file">{{ f.format.toUpperCase() }}</a>
      </span>
    </figcaption>
  </figure>
</template>
