"""Scissors manipulation motion-tracking RL task (ported from regrind).

A free-floating SharpaWave right hand tracks a retargeted human demonstration to
manipulate articulated scissors on a table, simulated with Newton/SolverMuJoCo.

The full regrind training recipe is replicated: exact observation/reward sets,
RSI (+ optional adaptive failure-focused sampling), trajectory augmentation,
gravity and push curricula, domain randomization, and observation delays. Not
ported: the Drake retargeting stage (lives in the regrind repo), object scale
randomization, and multi-segment demos.
"""
