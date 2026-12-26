"""Solve the tea task and render Newton surface samples with OVRTX."""
from pathlib import Path

from litchisim.render.ovrtx.native_capture import NativeCapture, main
from .scene import build


class TeaCapture(NativeCapture):
    def export_animation(self, fps):
        from pxr import Usd, UsdGeom
        from litchisim.render.ovrtx.task_sets import build_set

        source = super().export_animation(fps)
        room = build_set(source.parent, "steep", len(self.deformations), fps=fps)
        path = source.with_name("presentation.usda")
        stage = Usd.Stage.CreateNew(str(path))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.SetTimeCodesPerSecond(fps)
        stage.SetFramesPerSecond(fps)
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(len(self.deformations)-1)
        stage.GetRootLayer().subLayerPaths = [room.name, source.name]
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        stage.GetRootLayer().Save()
        return path


if __name__ == "__main__":
    main(build, Path(__file__).resolve().parents[3]/"configs/tea.yaml", capture_type=TeaCapture)
