# Art Appraiser Simulation

Reinforcement-learning MVP for a simulated humanoid art appraiser.

The agent learns which physical inspection actions to perform before making an
attribution-risk decision. It does not claim real-world authenticity. It learns a
humanoid workflow: orient its head/cameras, move an arm-mounted magnifier,
adjust raking light, request non-destructive scans, compare reference traits,
avoid unnecessary cost, and report uncertainty when evidence is weak.

## Run

```bash
cd /Users/kangsikseo
python3 -m art_appraiser_sim.train --episodes 3000 --eval 300
python3 -m art_appraiser_sim.demo
```

## Model

Humanoid actions:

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

Rewards combine final correctness, evidence quality, inspection cost, and
penalties for confident wrong calls. This creates an appraiser that learns
procedural judgment rather than only image classification.
