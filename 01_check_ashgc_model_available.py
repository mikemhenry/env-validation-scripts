#!/usr/bin/env python3
"""Check that the AshGC model required by OpenFF 2.3.0 is available.

This test intentionally pins both the force field and model name so a future
OpenFF release cannot silently change the acceptance criterion.
"""

from pathlib import Path

from openff.nagl_models import get_model
from openff.toolkit import ForceField

FORCE_FIELD = "openff-2.3.0.offxml"
ASHGC_MODEL = "openff-gnn-am1bcc-1.0.0.pt"


def main() -> None:
    force_field = ForceField(FORCE_FIELD)
    handler = force_field.get_parameter_handler("NAGLCharges")

    configured_model = str(handler.model_file)
    if configured_model != ASHGC_MODEL:
        raise RuntimeError(
            f"{FORCE_FIELD} uses {configured_model!r}; expected {ASHGC_MODEL!r}"
        )

    model_hash = getattr(handler, "model_file_hash", None)
    model_path = Path(get_model(ASHGC_MODEL, file_hash=model_hash))

    if not model_path.is_file():
        raise RuntimeError(f"AshGC model was not materialized at {model_path}")

    print(f"Force field: {FORCE_FIELD}")
    print(f"AshGC model: {ASHGC_MODEL}")
    if model_hash:
        print(f"Model hash: {model_hash}")
    print(f"Model path: {model_path}")
    print("AshGC model available: PASS")


if __name__ == "__main__":
    main()
