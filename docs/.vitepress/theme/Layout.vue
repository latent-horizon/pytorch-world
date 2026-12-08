<script setup lang="ts">
import DefaultTheme from 'vitepress/theme'
import { useRoute } from 'vitepress'
import { nextTick, onMounted, watch } from 'vue'
import Breadcrumbs from './Breadcrumbs.vue'
import Footer from './Footer.vue'
import { initContributors } from './contributors.js'

const route = useRoute()

// The contributors are plain markup; enhance them after every navigation.
function revealActiveSidebarLink() {
  if (!window.matchMedia('(min-width: 960px)').matches) return
  const link = document.querySelector('.VPSidebar .VPSidebarItem.is-active > .item > .link')
  link?.scrollIntoView({ block: 'nearest' })
}

const enhance = () =>
  nextTick(() => {
    initContributors()
    revealActiveSidebarLink()
  })
onMounted(enhance)
watch(() => route.path, enhance)
</script>

<template>
  <DefaultTheme.Layout>
    <template #doc-before>
      <Breadcrumbs />
    </template>
    <template #layout-bottom>
      <Footer />
    </template>
  </DefaultTheme.Layout>
</template>
