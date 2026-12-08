import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import Layout from './Layout.vue'
import NoteCards from './notes/NoteCards.vue'
import RegGeometry from './notes/RegGeometry.vue'
import RegLatentMaps from './notes/RegLatentMaps.vue'
import RegSuccess from './notes/RegSuccess.vue'
import RegTraining from './notes/RegTraining.vue'
import './horizon.css'
import './notes/notes.css'

export default {
  extends: DefaultTheme,
  Layout,
  enhanceApp({ app }) {
    app.component('RegSuccess', RegSuccess)
    app.component('RegGeometry', RegGeometry)
    app.component('RegTraining', RegTraining)
    app.component('RegLatentMaps', RegLatentMaps)
    app.component('NoteCards', NoteCards)
  }
} satisfies Theme
