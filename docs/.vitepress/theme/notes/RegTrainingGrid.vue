<script setup lang="ts">
import { computed } from 'vue'
import { GROUPS, METHODS, tasksIn } from './regularizers'
import RegTraining from './RegTraining.vue'

const COLORS: Record<string, string> = {
  sigreg: 'var(--tw-series-2)',
  vicreg: 'var(--tw-series-3)',
  svreg: 'var(--tw-series-4)',
  slow_svreg: 'var(--tw-series-1)'
}

const props = withDefaults(defineProps<{ group: string; caption?: boolean }>(), { caption: true })
const tasks = computed(() => tasksIn(props.group))
const label = computed(() => GROUPS.find(([g]) => g === props.group)![1])
</script>

<template>
  <figure class="tw-chart">
    <div class="tw-chart__heading">{{ label }} · prediction loss</div>
    <div class="tw-legend">
      <span v-for="[method, name] in METHODS" :key="method"><i :style="{ background: COLORS[method] }" />{{ name }}</span>
    </div>
    <div class="tw-grid">
      <RegTraining v-for="task in tasks" :key="task.key" :task="task.key" compact :caption="false" />
    </div>
    <figcaption v-if="caption">
      Prediction loss during training, first seed, log scale; a 5-point moving average over the raw trace.
    </figcaption>
  </figure>
</template>
