# Isothermal gas exchange

[`PneumaticChamber.step`](../../pneumatic.py) updates the amount of gas
in a chamber at fixed temperature. It adds the incoming gas, then
relaxes the chamber toward ambient pressure if the vent is open.
Absolute pressure follows `p = n R T / V`. Halving the sealed volume
with no flow doubles the pressure.

The CPU method takes a standard volume flow rate (m³/s).
[`gas_exchange`](../../pneumatic_batch.py) takes the standard volume
already integrated over one step (m³).
