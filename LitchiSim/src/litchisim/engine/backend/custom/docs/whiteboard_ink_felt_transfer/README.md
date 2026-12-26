# Whiteboard ink removal and drying

[`InkField.wipe_tick`](../../../../../../../demos/laboratory/_board_wipe/ink.py)
tracks how wet and dry ink move between the board and felt. Wet ink can smear
under pressure and sliding. Dry residue comes off when shear exceeds a
threshold, and loose residue can leave a haze. Between strokes, `dry(dt)`
reduces the wet fraction exponentially. After one drying time constant, about
37% of the initial wet fraction remains.
