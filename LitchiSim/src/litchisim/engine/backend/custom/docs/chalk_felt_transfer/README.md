# Chalk removal and redeposition

[`ChalkField.wipe_tick`](../../../../../../../demos/laboratory/_board_wipe/chalk.py)
uses pressure and sliding distance to move chalk between the board and felt.
Chalk on raised areas comes off more readily than chalk in pores. As the felt
fills, it picks up less powder. Chalk pushed ahead of the eraser can form a
ridge, while chalk released behind it leaves a streak. Stored powder affects
the next stroke, even after reversing direction.
