import { defineConfig, type DefaultTheme } from 'vitepress'
import { LOCALES, translate } from './i18n'
import { torchWorld } from './markdown'

const repo = 'https://github.com/latent-horizon/pytorch-world'

type Item = DefaultTheme.SidebarItem

// The nav and sidebars of one locale ('root' is English). Every page exists in every locale (prepare.py copies the
// English page where there is no translation), so every link takes the locale prefix.
function site(key: string) {
  const prefix = key === 'root' ? '' : `/${key}`
  const t = (text: string) => translate(key, text)
  const l = (link: string) => prefix + link
  const page = (text: string, link: string): Item => ({ text: t(text), link })
  const group = (text: string, items: Item[], collapsed = true): Item => ({ text: t(text), items, collapsed })

  const gettingStarted: Item[] = [
    page('Overview', l('/')),
    page('Installation', l('/getting-started/installation')),
    page('Quick start', l('/getting-started/quickstart')),
    page('Concepts', l('/getting-started/concepts'))
  ]

  const guides: Item[] = [
    page('Overview', l('/guides/')),
    group('Bring your own', [
      page('Model', l('/guides/custom-model')),
      page('Environment', l('/guides/custom-environment')),
      page('Dataset', l('/guides/custom-dataset')),
      page('Planner', l('/guides/custom-planner')),
      page('Regularizer', l('/guides/custom-regularizer'))
    ]),
    page('Coding agents', l('/guides/coding-agents')),
    group('Train and evaluate', [
      page('Training', l('/guides/training')),
      page('Cloud GPUs', l('/guides/cloud-gpus')),
      page('Masking', l('/guides/masking')),
      page('Planning', l('/guides/planning')),
      page('Safety', l('/guides/safety')),
      page('Metrics', l('/guides/metrics')),
      page('Figures', l('/guides/plots'))
    ]),
    group('Benchmarks', [
      page('Results', l('/guides/results')),
      page('Reproduction report', l('/guides/reproduction')),
      page('Benchmark experiments', l('/guides/benchmark-environments')),
      page('Pixel worlds', l('/guides/environments'))
    ])
  ]

  const models: Item[] = [
    page('Overview', l('/models/')),
    group('JEPA', [
      page('Overview', l('/models/jepa/')),
      group('Action', [
        page('LeWM', l('/models/jepa/lewm')),
        page('PLDM', l('/models/jepa/pldm')),
        page('LpWM', l('/models/jepa/lpwm')),
        page('SVReg and Slow SVReg', l('/models/jepa/svreg')),
        page('Flow-JEPA', l('/models/jepa/flowjepa')),
        page('Variational JEPA', l('/models/jepa/varjepa')),
        page('HWM', l('/models/jepa/hwm')),
        page('H-JEPA', l('/models/jepa/hjepa')),
        page('AdaJEPA', l('/models/jepa/adajepa')),
        page('TD-JEPA', l('/models/jepa/tdjepa')),
        page('Causal-JEPA', l('/models/jepa/causaljepa')),
        page('CF-JEPA', l('/models/jepa/cfjepa')),
        page('LeWAM', l('/models/jepa/lewam')),
        page('RoboJEPA', l('/models/jepa/robojepa'))
      ]),
      group('Vision', [
        page('I-JEPA', l('/models/jepa/ijepa')),
        page('LeJEPA', l('/models/jepa/lejepa')),
        page('V-JEPA', l('/models/jepa/vjepa')),
        page('V-JEPA 2.1', l('/models/jepa/vjepa21')),
        page('LeVJEPA', l('/models/jepa/levjepa'))
      ]),
      group('Vision-language', [page('VL-JEPA', l('/models/jepa/vljepa'))]),
      group('Vision-language-action', [page('VLA-JEPA', l('/models/jepa/vlajepa'))])
    ]),
    group('DINO', [
      page('Overview', l('/models/dino/')),
      page('DINOv2', l('/models/dino/dinov2')),
      page('DINO-WM', l('/models/dino/dinowm'))
    ]),
    group('TD-MPC', [page('Overview', l('/models/tdmpc/')), page('TD-MPC2', l('/models/tdmpc/tdmpc2'))]),
    group('Dreamer', [page('Overview', l('/models/dreamer/')), page('DreamerV3', l('/models/dreamer/dreamerv3'))]),
    group('World action models', [page('Overview', l('/models/wam/')), page('DreamZero', l('/models/wam/dreamzero'))])
  ]

  const environments: Item[] = [page('Overview', l('/environments/'))]

  const datasets: Item[] = [
    page('Overview', l('/datasets/')),
    page('Trajectories', l('/datasets/trajectories')),
    page('MedMNIST', l('/datasets/medmnist')),
    page('Medical VQA', l('/datasets/medical-vqa'))
  ]

  const modules = ['nn', 'masks', 'losses', 'models', 'planning', 'safety', 'envs', 'datasets', 'evaluation', 'metrics', 'utils', 'plots', 'hub']
  const api: Item[] = [page('Overview', l('/api/')), ...modules.map((m) => page(`torch_world.${m}`, l(`/api/${m}`)))]

  const nav: DefaultTheme.NavItem[] = [
    { text: t('Get started'), link: l('/getting-started/installation'), activeMatch: `^${prefix}/getting-started/` },
    { text: t('Guides'), link: l('/guides/'), activeMatch: `^${prefix}/guides/` },
    { text: t('Models'), link: l('/models/'), activeMatch: `^${prefix}/models/` },
    {
      text: t('Environments'),
      link: l('/environments/'),
      activeMatch: `^${prefix}/environments/`
    },
    { text: t('Datasets'), link: l('/datasets/'), activeMatch: `^${prefix}/datasets/` },
    { text: t('Notes'), link: l('/notes/'), activeMatch: `^${prefix}/notes/` },
    { text: 'API', link: l('/api/'), activeMatch: `^${prefix}/api/` },
    {
      text: t('Project'),
      items: [
        { text: t('Contributing'), link: l('/contributing') },
        { text: t('Changelog'), link: l('/changelog') }
      ]
    }
  ]

  const sidebar: Item[] = [
    group('Get started', gettingStarted, false),
    group('Guides', guides),
    group('Models', models),
    group('Environments', environments),
    group('Datasets', datasets),
    group('API', api),
    group('Project', [page('Contributing', l('/contributing')), page('Changelog', l('/changelog'))], false)
  ]
  return { nav, sidebar }
}

const en = site('root')

function localeTheme(key: string): DefaultTheme.Config {
  const { theme } = LOCALES[key]
  const { nav, sidebar } = site(key)
  return {
    nav,
    sidebar,
    outline: { level: [2, 3], label: theme.outline },
    docFooter: { prev: theme.prev, next: theme.next },
    darkModeSwitchLabel: theme.appearance,
    lightModeSwitchTitle: theme.toLight,
    darkModeSwitchTitle: theme.toDark,
    sidebarMenuLabel: theme.menu,
    returnToTopLabel: theme.top,
    langMenuLabel: theme.language,
    notFound: { title: theme.notFound[0], quote: theme.notFound[1], linkText: theme.notFound[2], link: `/${key}/` }
  }
}

function searchLocale(key: string) {
  const [button, noResults, select, navigate, close, reset, back, details] = LOCALES[key].theme.search
  return {
    translations: {
      button: { buttonText: button, buttonAriaLabel: button },
      modal: {
        noResultsText: noResults,
        resetButtonTitle: reset,
        backButtonTitle: back,
        displayDetails: details,
        footer: { selectText: select, navigateText: navigate, closeText: close }
      }
    }
  }
}

export default defineConfig({
  title: 'PyTorch World',
  description: 'World models library for PyTorch',
  base: '/pytorch-world/',
  cleanUrls: true,
  lastUpdated: false,
  // Pages not yet translated, notebooks and the API reference among them, are English copies that prepare.py writes
  // to docs/_fallback/<locale>/.
  rewrites: { '_fallback/:rest*': ':rest*' },
  locales: {
    root: { label: 'English', lang: 'en-US' },
    ...Object.fromEntries(
      Object.entries(LOCALES).map(([key, locale]) => [
        key,
        { label: locale.label, lang: locale.lang, description: locale.description, themeConfig: localeTheme(key) }
      ])
    )
  },
  head: [
    ['link', { rel: 'icon', type: 'image/png', href: '/pytorch-world/logo.png' }],
    ['link', { rel: 'preconnect', href: 'https://fonts.googleapis.com' }],
    ['link', { rel: 'preconnect', href: 'https://fonts.gstatic.com', crossorigin: '' }],
    ['link', { rel: 'stylesheet', href: 'https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&display=swap' }],
    ['meta', { property: 'og:title', content: 'PyTorch World' }],
    ['meta', { property: 'og:description', content: 'World models library for PyTorch' }],
    ['meta', { property: 'og:url', content: 'https://latent-horizon.github.io/pytorch-world/' }]
  ],
  // The local search index is one lazily loaded chunk per locale of about 700 kB.
  vite: { build: { chunkSizeWarningLimit: 1000 } },
  markdown: {
    math: true,
    config: (md) => md.use(torchWorld)
  },
  themeConfig: {
    logo: '/logo.png',
    nav: en.nav,
    sidebar: en.sidebar,
    socialLinks: [{ icon: 'github', link: repo }],
    search: {
      provider: 'local',
      options: {
        locales: Object.fromEntries(Object.keys(LOCALES).map((key) => [key, searchLocale(key)])),
        // Search the API reference by its docs, not by the folded source of every object.
        _render(src, env, md) {
          const html = md.render(src, env)
          if (env.frontmatter?.search === false) return ''
          return html.replace(/<details class="api-source">[\s\S]*?<\/details>/g, '')
        }
      }
    },
    outline: { level: [2, 3], label: 'On this page' }
  }
})
