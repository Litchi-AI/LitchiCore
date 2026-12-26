# Adhesion and drag on a wet patch

[`film_force`](../../../../../../../demos/food/meat_transfer/contact.py)
models the extra pull and drag between wet surfaces. Pressing them together
increases the wet fraction over time. Sliding and separation reduce it. The
wetted area determines how strongly the liquid pulls the surfaces together and
resists sliding. Reversing the slip reverses the shear force. Once the gap
reaches the 1.25 mm bridge length, both forces vanish.
