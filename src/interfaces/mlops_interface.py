"""
Public-snapshot stub. The real Gradio MLOps dashboard is not part of this
release (see README.md "Model weights" / KNOWN_LIMITATIONS.md). This module
exists only so main_production_final.py's optional dashboard-wiring code
does not crash at startup — it performs no scoring, decision, or UI work.
"""


class _NoOpDemo:
    def launch(self, *args, **kwargs):
        pass


CSS = ""


def init_mlops_interface(*args, **kwargs):
    pass


def build_mlops_interface(*args, **kwargs):
    return _NoOpDemo()
