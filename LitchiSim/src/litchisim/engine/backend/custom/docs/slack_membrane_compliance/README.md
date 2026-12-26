# Slack membrane equilibrium

[`SlackMembraneCompliance`](../../pneumatic.py) predicts the volume
of a flexible envelope for a fixed amount of gas. While the membrane
is slack, it unfolds at ambient pressure. Once taut, stretching it
requires extra pressure that grows with the linear and cubic terms
of the stretch beyond rest.

[`equilibrium_volume`](../../pneumatic_batch.py) bisects the stretch
until gas pressure balances ambient pressure plus membrane resistance.
A negative result signals that the required stretch is outside the
allowed range.
