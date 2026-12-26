# Enthalpy and melting of a solid

[`EnthalpySolid`](../../phase_change.py) tracks energy per unit mass
in a solid. [Heat exchange](../../phase_change_batch.py) moves energy
between neighbouring cells and through exposed faces. Below the
melting point, added heat raises temperature. At the melting point
it melts material while temperature stays fixed.

Starting from solid at the melting point, adding half the latent heat
melts half the mass. Once a cell melts completely, the caller handles
the liquid's motion and further heating.
