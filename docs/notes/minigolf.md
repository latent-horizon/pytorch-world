---
sidebar: false
aside: false
prev: false
next: false
---

<script setup>
import holes from '../../experiments/minigolf/figures/holes.png'
import dogleg from '../../experiments/minigolf/figures/play_dogleg_sigreg.gif'
import spiral from '../../experiments/minigolf/figures/play_spiral_sigreg.gif'
import straight from '../../experiments/minigolf/figures/play_straight_sigreg.gif'
</script>

<div class="tw-post">

<span class="tw-post__meta">December 2026 · <a href="https://github.com/latent-horizon/pytorch-world/tree/main/experiments/minigolf">code and data</a></span>

# Mini-golf from pixels: a JEPA sinks the hard holes and lips out on the easy ones

We trained a JEPA world model on random shots, gave it a picture of the ball in the cup, and let CEM plan its shots on our 13 [mini-golf holes](../environments/index.md#mini-golf). It plays well. With SIGReg its success rate, the share of trials that hole out within the shot budget, is 80% across the 13 holes, against 14% for random shots and 91% for the same planner using the true simulator. On the hard holes, which random shots rarely solve, it is 97%. It struggles where a beginner would not: on short open lanes it reaches the cup too fast and lips out.

## The game

One action `(dx, dy)` is one shot: its direction and, by its length, its power. The ball rolls with friction and bounces off rails and round posts. Slopes pull it downhill and sand brakes it hard. A ball that stops in water goes back to where it was played. It drops in the cup only if it arrives slowly. Each step simulates the whole shot, so the model sees the ball at rest, one frame per shot.

<figure class="tw-chart"><img :src="holes" alt="The 13 holes, easiest first" /><figcaption>The 13 holes at the 64-pixel resolution the models see, easiest first, left to right.</figcaption></figure>

The holes come in three tiers, ranked by how often random shots hole out. Easy holes allow 4 shots, medium 6 and hard 8.

| tier | holes |
|---|---|
| easy | valley, straight, uphill, water |
| medium | posts, island, pinball, dogleg |
| hard | sand, maze, zigzag, spiral, bunkers |

## Setup

For each hole we trained `RegJEPA` on 8,192 sequences of 9 uniformly random shots, each from a random resting position. The model has a ViT encoder at 64 × 64 pixels, a 128-dimensional latent and a history of 3 frames, and was trained for 5 epochs, about 9 minutes on one GB10. We used the two regularizers that did best in the [regularizer comparison](regularizers.md): SIGReg (best on easy goals) and Slow SVReg (best on hard goals), with 3 seeds each.

The planner is CEM, 2 shots ahead with 512 samples and 8 iterations, replanning after every shot from the last three frames. Its cost is the latent distance to the image of the ball in the cup. Every trial starts on the tee, with 32 trials per hole and seed.

Three baselines plan with the true simulator instead of a model, using the same CEM. They differ only in what they score:

| baseline | scores |
|---|---|
| Sim · line | straight-line distance from the ball to the cup |
| Sim · path | path length to the cup around rails and water |
| Sim · SIGReg cost | the trained SIGReg model's latent distance to the goal image, so the true dynamics are paired with the model's goal cost |

## Success rate

A trial succeeds when the ball drops in the cup within the hole's shot budget. The success rate is the share of trials that succeed, from the tee, over every trial of every seed: 96 trials per hole for each method (32 for random shots), and 384 to 480 per tier.

<GolfSuccess />

<GolfMatrix measure="holed" />

SIGReg holes every trial of maze, zigzag and bunkers, 99% of posts, 98% of dogleg and 95% of sand. On the hard tier it matches the simulator planner that knows the course (97% against 98%). Slow SVReg is as good on average (77%) but less reliable: some seeds fail outright. On sand its three seeds hole 0%, 19% and 78% of trials, and on bunkers 100%, 0% and 97%.

## Easy holes are the hard ones

For the models the tiers run backwards. SIGReg's success rate is 51% on easy holes and 97% on hard ones. The simulator planner with the path cost runs the same way, from 83% to 98%, so part of this is the budget: easy holes allow 4 shots, hard ones 8. The rest is speed. On an open lane nothing slows the ball but friction, so a shot must be strong enough to reach the cup and weak enough to drop in it. In a walled course the rails absorb speed on every bounce.

<GolfMatrix measure="closest" />

The misses are near misses. On the straight lane SIGReg's closest approach averages 6% of the tee's distance to the cup, yet its success rate there is only 61%.

## Inside the planner

Each replay pairs the real game with what the model sees at the same moment. The background of the right panel is the model's goal cost: the latent distance between a frame with the ball resting at that spot and the goal image, darker meaning closer. The dots are where the model imagines the candidate shots of CEM's last iteration end up, the white ring is where it imagines the chosen shot ends, and the green cross is where the ball really stopped. A JEPA has no decoder, so imagined positions are read from its predicted latents by a linear probe, fit on its own predictions of held-out random shots.

<figure class="tw-replay"><img :src="straight" alt="SIGReg on the straight lane, beside the model's view" /><figcaption>Straight lane, SIGReg. The imagined landings cluster on the cup and the cost map is darkest around it, yet the real ball rolls past: the model plans the right place with the wrong speed.</figcaption></figure>

The goal is not misplaced. For 85% of the 78 trained models (13 holes × 2 regularizers × 3 seeds), the bottom of the cost map lies within the cup's radius, and how far it misses does not track the success rate (Spearman ρ 0.14). What fails on the open lanes is the dynamics: whether a shot drops or rolls past depends on a speed threshold the frames before and after the shot barely show.

<figure class="tw-replay"><img :src="dogleg" alt="SIGReg on the dogleg, beside the model's view" /><figcaption>Dogleg, SIGReg. Some imagined landings sit inside the corner rail: the model imagines shots that cut through the wall toward the cup. Here the real shots still find their way around the corner and finish the hole.</figcaption></figure>

## The spiral: a learned model does better than true dynamics

The spiral is the one hole where a straight-line goal is a trap. The cup sits in the centre, and the column left of the tee is a dead end that brings the ball closer in a straight line. The line-cost simulator planner goes in and never comes out: 0% holed, with the closest approach equal to the tee's distance. Planning with the true dynamics and the SIGReg model's latent cost fails the same way, also 0%. That cost is not a straight-line cost everywhere: on zigzag, where the line cost holes 15%, it holes 98%.

Yet the same SIGReg model, planning with its own learned dynamics, has a 92% success rate on the spiral, and Slow SVReg 85%. We do not have a full explanation. On spiral, the model's one-shot predictions rank shots from the tee unlike their real outcomes: the Spearman ρ between predicted and true latent cost is 0.55 over 864 shots, against 0.90 on zigzag and 0.83 on the straight lane (seed 0). The model's imagined outcomes depart most from reality on the one hole where that helps, so its success there likely comes through prediction error. It is not evidence that the model plans around obstacles: as on the dogleg, its imagined landings do not respect the rails.

<figure class="tw-replay"><img :src="spiral" alt="SIGReg on the spiral, beside the model's view" /><figcaption>Spiral, SIGReg. The cost map is dark at the centre and bright at the edges; with true dynamics it leads the planner into the dead-end column left of the tee. The model's own imagined landings lead it around the outside instead.</figcaption></figure>

## What the probes say

<GolfMatrix measure="position_r2" />

A linear probe reads where the ball comes to rest from the model's prediction of the frame after a shot. R² ranges from 0.21 (Slow SVReg on pinball) to 0.98 (SIGReg on bunkers). It is higher on corridors and narrow fairways, where rails confine the ball, than on open lanes and post fields. Across the 26 (hole, model) rows its Spearman correlation with the success rate is 0.38: knowing where the ball stops explains some of the success, not most of it.

## Summary

- A JEPA world model trained only on random shots plays mini-golf from pixels. SIGReg's success rate is 80% across 13 holes (random shots: 14%), and 97% on the hard tier, level with a planner that has the true simulator and path cost.
- The hard part is speed control on open lanes, not routing or the goal. SIGReg's success rate is 51% on easy holes, though part of the gap is their 4-shot budget against 8 on hard holes, and the bottom of its cost map sits on the cup for 85% of models.
- With the true dynamics, the model's latent cost is a straight-line cost on the spiral (0% holed). The model holes 92% there anyway, likely through prediction error, so this does not show that it plans around obstacles.
- Slow SVReg matches SIGReg on average but is less reliable across seeds, failing whole seeds on sand and bunkers.

</div>
