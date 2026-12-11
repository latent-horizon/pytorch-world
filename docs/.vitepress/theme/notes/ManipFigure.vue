<script setup lang="ts">
const FIGURES = import.meta.glob('../../../../experiments/manipulation/figures/*.{png,webp,gif}', {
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
    <div class="tw-media">
      <img :src="shown?.url" :alt="alt" />
      <span v-if="replay" class="tw-downloads">
        <a v-for="f in files" :key="f.file" :href="f.url" :download="f.file" :aria-label="`Download ${f.file}`">
          <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2v8m0 0L4.5 6.5M8 10l3.5-3.5M3 13h10" /></svg>
          {{ f.format.toUpperCase() }}
        </a>
      </span>
    </div>
    <figcaption><slot /></figcaption>
  </figure>
</template>
