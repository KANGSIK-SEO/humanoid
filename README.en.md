# Humanoid Art Appraiser

Simulation-first reinforcement-learning MVP for a humanoid art appraiser.

The agent learns which physical inspection actions to perform before making an
attribution-risk decision. It does not claim real-world authenticity. It learns a
humanoid workflow: orient its head/cameras, move an arm-mounted magnifier,
adjust raking light, request non-destructive scans, compare reference traits,
avoid unnecessary cost, and report uncertainty when evidence is weak.

## Run

```bash
python3 -m art_appraiser_sim.train --episodes 4000 --eval 400
python3 -m art_appraiser_sim.demo
```

## Humanoid Actions

- orient head camera
- move arm to label/back
- position arm magnifier
- adjust raking light
- inspect metadata
- inspect material
- inspect date
- inspect culture
- inspect signature
- inspect surface aging
- run reference comparison
- run lab test
- decide authentic
- decide forged
- request expert review

## Current Evaluation

The included trained Q-learning policy was evaluated over 400 simulated cases:

- accuracy excluding expert-review cases: 99.18%
- expert-review rate: 8%
- forged-as-authentic rate: 0.75%
- average steps: 10.59

This is a synthetic procedural benchmark. Real appraisal still requires expert
review, provenance research, material science, and physical inspection.
