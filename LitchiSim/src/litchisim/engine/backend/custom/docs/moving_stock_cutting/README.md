# Cutting and contact of moving stock

[`MovingStock`](../../moving_stock.py) predicts how a workpiece cuts,
separates and moves. The [blade update](../../stock_topology.py) measures
advance in each fragment's own frame. Moving the blade and workpiece
together makes no new cut. Relative advance exposes new surface, and
fracture toughness times new area gives the work the blade must supply.

The [contact step](../../stock_contact.py) combines cutting forces,
support and friction to update motion and compression. When a cut
separates pieces, each inherits the parent's motion and can be cut again.
