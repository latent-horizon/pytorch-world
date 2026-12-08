<script setup lang="ts">
import { POSTS } from './posts'

const props = withDefaults(defineProps<{ compact?: boolean; base?: string }>(), { compact: false, base: './' })
</script>

<template>
  <div :class="props.compact ? 'tw-minicards' : 'tw-posts--cards'">
    <a
      v-for="post in POSTS"
      :key="post.slug"
      :class="props.compact ? 'tw-minicard' : 'tw-card'"
      :href="`${props.base}${post.slug}`"
    >
      <div
        :class="props.compact ? 'tw-minicard__image' : 'tw-card__image'"
        :style="{ backgroundImage: `url(${post.image})` }"
      />
      <div :class="props.compact ? 'tw-minicard__body' : 'tw-card__body'">
        <span class="tw-post__meta">{{ post.date }}</span>
        <h3 v-if="!props.compact" class="tw-card__title">{{ post.title }}</h3>
        <span v-else class="tw-minicard__title">{{ post.title }}</span>
        <p v-if="!props.compact" class="tw-card__summary">{{ post.summary }}</p>
        <div v-if="!props.compact" class="tw-card__tags">
          <span v-for="tag in post.tags" :key="tag">{{ tag }}</span>
        </div>
      </div>
    </a>
  </div>
</template>
