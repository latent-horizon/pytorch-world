import golfHoles from '../../../../experiments/minigolf/figures/holes.png'
import latentMaps from '../../../../experiments/regularizers/figures/latent_maps.png'
import manipulation from '../../../../experiments/manipulation/figures/success.png'

export const POSTS = [
  {
    slug: 'manipulation',
    date: 'December 2026',
    title: 'How often a manipulation world model reaches its goal',
    summary:
      'RoboJEPA, DINO-WM, DINO-WM with joint state and LeWAM on OGBench cubes. With a planner they reach 88% to 94% of goals 25 steps ahead, and joint state lifts two-cube goals to 91%; the OGBench benchmark goals, as close but drawn with the arm at rest, stay at 0%.',
    image: manipulation,
    tags: ['JEPA', 'manipulation', 'planning']
  },
  {
    slug: 'minigolf',
    date: 'December 2026',
    title: 'Latent planning in mini-golf: horizon, model exploitation and seed ensembles',
    summary:
      'A JEPA trained on random shots reaches an 80% success rate on 13 holes, 97% on the hard ones, with a view of what it sees as it plans. It loses the easy ones by planning too far ahead, and planning with three seeds together lifts it to 85%.',
    image: golfHoles,
    tags: ['JEPA', 'planning', 'games']
  },
  {
    slug: 'regularizers',
    date: 'December 2026',
    title: 'Which anti-collapse regularizer lets a JEPA plan through walls?',
    summary:
      'SIGReg, VICReg, SVReg and Slow SVReg on one world model, three mazes and five puzzles in two views. Slow SVReg wins the mazes; no regularizer solves a puzzle.',
    image: latentMaps,
    tags: ['JEPA', 'regularizers', 'planning']
  }
]
