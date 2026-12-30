"""CUDA policy entry points for the existing physical demos."""

from litchisim.rl.batched import register_batch

register_batch("Banana", "demos.food.banana.training", 6)
register_batch("DispenseSoftServe", "demos.food.dispense_soft_serve.training", 5)
register_batch("DriveNail", "demos.industrial.drive_nail.training", 7, residual=True)
register_batch("GranularBag", "demos.laboratory.granular_bag.training", 5)
register_batch("PipetteTransferPair", "demos.laboratory.pipette_transfer.training", 7, residual=True)
register_batch("PlasticBag", "demos.household.plastic_bag.training", 8)
register_batch("PullNail", "demos.industrial.pull_nail.training", 7, residual=True)
register_batch("ShovelSnow", "demos.household.shovel_snow.training", 3)
register_batch("Tea", "demos.food.tea.training", 5)
register_batch("ThermalPartialPourStirred", "demos.laboratory.thermal_partial_pour.training", 2, residual=True)
register_batch("ThermalPartialPourStirredNative", "demos.laboratory.thermal_partial_pour.training_native", 2, residual=True)
register_batch("Toothpaste", "demos.household.toothpaste.training", 4)
