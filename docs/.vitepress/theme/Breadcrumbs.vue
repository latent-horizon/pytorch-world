<script setup lang="ts">
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'
import { useSidebar } from 'vitepress/theme'
import type { DefaultTheme } from 'vitepress'
import { translate } from '../i18n'

const { page, localeIndex } = useData()
const { sidebar } = useSidebar()

const localeRoot = computed(() => (localeIndex.value === 'root' ? '/' : `/${localeIndex.value}/`))
const home = computed(() => withBase(localeRoot.value))

function pageLink(relativePath: string): string {
  return '/' + relativePath.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, '')
}

function findTrail(items: DefaultTheme.SidebarItem[], link: string): string[] | null {
  for (const item of items) {
    if (item.link === link) return [item.text ?? '']
    const below = item.items && findTrail(item.items, link)
    if (below) return [item.text ?? '', ...below]
  }
  return null
}

const trail = computed(() => {
  const link = pageLink(page.value.relativePath)
  return link === localeRoot.value ? null : findTrail(sidebar.value, link)
})
</script>

<template>
  <nav v-if="trail" class="tw-breadcrumbs" aria-label="Breadcrumbs">
    <a :href="home" class="tw-breadcrumbs__home" :aria-label="translate(localeIndex, 'Home')">
      <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
        <path fill="currentColor" d="M12 3.2 2.5 11h2.7v9h5.3v-6h3v6h5.3v-9h2.7z" />
      </svg>
    </a>
    <template v-for="(text, index) in trail" :key="index">
      <span class="tw-breadcrumbs__sep" aria-hidden="true">›</span>
      <span
        :class="{ 'tw-breadcrumbs__current': index === trail.length - 1 }"
        :aria-current="index === trail.length - 1 ? 'page' : undefined"
        >{{ text }}</span
      >
    </template>
  </nav>
</template>
