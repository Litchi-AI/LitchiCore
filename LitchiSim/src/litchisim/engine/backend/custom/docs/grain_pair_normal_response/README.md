# Normal contact between finite grains

[`GrainNormalContacts.integrate`](../../../../../../../demos/laboratory/granular_bag/grain_contacts.py)
uses the velocities from the material point method (MPM) to move grains in
short steps. Overlapping grains push each other apart along the line between
their centres. The force grows with overlap, includes damping from the
relative normal speed and is clamped at zero to prevent attraction. A pair
receives opposite impulses. Without overlap, each grain follows its MPM
velocity.

Pass a rectangular integer array of disjoint particle IDs for independent
worlds. Each row has a separate cell table. An active grain joins one
linked list. A query checks the exact cell in each of 27 neighbouring
buckets, so hash collisions cannot add duplicate forces. The tables
require no host rebuild or fixed neighbour limit. Inactive grains never
enter the lists. The complete bag also needs coupled cloth and MPM grids.
