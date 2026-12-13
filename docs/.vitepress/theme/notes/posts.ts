import golfHoles from '../../../../experiments/minigolf/figures/holes.png'
import latentMaps from '../../../../experiments/regularizers/figures/latent_maps.png'
import manipulation from '../../../../experiments/manipulation/figures/held_out.png'

export const POSTS = [
  {
    slug: 'manipulation',
    date: 'December 2026',
    title: 'What a manipulation world model learns, and how far it plans',
    summary:
      'One RoboJEPA recipe on eight OGBench, RoboCasa and RoboDojo tasks. It learns what the actions do, and once the planner stays near the data it reaches 91% of cube goals 25 steps away; the OGBench benchmark goals, as close but with the arm at rest in the goal image, stay at 0% for every planner.',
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
