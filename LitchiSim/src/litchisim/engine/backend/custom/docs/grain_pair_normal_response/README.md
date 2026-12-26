# Normal contact between finite grains

[`GrainNormalContacts.integrate`](../../../../../../../demos/laboratory/granular_bag/grain_contacts.py)
uses the velocities from the material point method (MPM) to move grains in
short steps. Overlapping grains push each other apart along the line between
their centres. The force grows with overlap, includes damping from the
relative normal speed and is clamped at zero to prevent attraction. A pair
receives opposite impulses. Without overlap, each grain follows its MPM
velocity.
