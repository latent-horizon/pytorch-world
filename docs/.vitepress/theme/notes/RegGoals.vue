<script setup lang="ts">
import data from '../../../../experiments/regularizers/figures/goals.json'
import { GROUPS, tasksIn } from './regularizers'

const STRIPS = Object.fromEntries(
  Object.entries(
    import.meta.glob<string>('../../../../experiments/regularizers/figures/goals_*.png', { eager: true, import: 'default' })
  ).map(([path, url]) => [path.match(/goals_(.+)\.png$/)![1], url])
)
const SEPARATION = data as Record<string, Record<'easy' | 'hard', string>>
const LEVELS = ['easy', 'hard'] as const

const groups = GROUPS.filter(([group]) => group !== 'first_person').map(([group, label]) => ({
  label: group === 'top' ? 'Puzzles' : label,
  tasks: tasksIn(group).filter((task) => STRIPS[task.key])
}))

const frame = (task: string, i: number) => ({
  backgroundImage: `url(${STRIPS[task]})`,
  backgroundPosition: `${(i * 100) / 3}% 0`
})
</script>

<template>
  <figure class="tw-chart">
    <div class="tw-chart__heading">Easy and hard goals</div>
    <div class="tw-goals">
      <span />
      <span v-for="level in LEVELS" :key="level" class="tw-goals__head">{{ level }} · start → goal</span>
      <template v-for="g in groups" :key="g.label">
        <span class="tw-matrix__group">{{ g.label }}</span>
        <template v-for="task in g.tasks" :key="task.key">
          <span class="tw-matrix__task">{{ task.label }}</span>
          <span v-for="(level, j) in LEVELS" :key="level" class="tw-goals__pair">
            <span class="tw-goals__frame" :style="frame(task.key, 2 * j)" />
            <span class="tw-goals__arrow">→</span>
            <span class="tw-goals__frame" :style="frame(task.key, 2 * j + 1)" />
            <span class="tw-goals__far">{{ SEPARATION[task.key][level] }}</span>
          </span>
        </template>
      </template>
    </div>
    <figcaption>
      The first of the 32 episodes per level, as the planner sees it (64×64), and how far the goal is along the shortest
      path. First-person tasks use the same starts and goals, seen from the agent.
    </figcaption>
  </figure>
</template>
