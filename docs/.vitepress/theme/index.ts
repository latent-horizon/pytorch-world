import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import Layout from './Layout.vue'
import NoteCards from './notes/NoteCards.vue'
import RegGoals from './notes/RegGoals.vue'
import RegLatentMaps from './notes/RegLatentMaps.vue'
import RegMatrix from './notes/RegMatrix.vue'
import RegScatter from './notes/RegScatter.vue'
import RegTraining from './notes/RegTraining.vue'
import RegTrainingGrid from './notes/RegTrainingGrid.vue'
import GolfFigure from './notes/GolfFigure.vue'
import GolfMatrix from './notes/GolfMatrix.vue'
import GolfSuccess from './notes/GolfSuccess.vue'
import ManipFigure from './notes/ManipFigure.vue'
import './horizon.css'
import './notes/notes.css'

export default {
  extends: DefaultTheme,
  Layout,
  enhanceApp({ app }) {
    app.component('RegGoals', RegGoals)
    app.component('RegMatrix', RegMatrix)
    app.component('RegScatter', RegScatter)
    app.component('RegTraining', RegTraining)
    app.component('RegTrainingGrid', RegTrainingGrid)
    app.component('RegLatentMaps', RegLatentMaps)
    app.component('NoteCards', NoteCards)
    app.component('GolfFigure', GolfFigure)
    app.component('GolfMatrix', GolfMatrix)
    app.component('GolfSuccess', GolfSuccess)
    app.component('ManipFigure', ManipFigure)
  }
} satisfies Theme
