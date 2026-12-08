import golfHoles from '../../../../experiments/minigolf/figures/holes.png'
import latentMaps from '../../../../experiments/regularizers/figures/latent_maps.png'

export const POSTS = [
  {
    slug: 'minigolf',
    date: 'December 2026',
    title: 'A world model learns mini-golf from random shots, and misses the easy holes by planning too far ahead',
    summary:
      'A JEPA trained on random shots reaches an 80% success rate on 13 holes, 97% on the hard ones, with a view of what it sees as it plans. It loses the easy ones by planning too far ahead.',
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
