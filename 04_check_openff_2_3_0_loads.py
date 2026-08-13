#!/usr/bin/env python3
"""Check that the contracted OpenFF 2.3.0 force field loads with AshGC."""

from openff.toolkit import ForceField

FORCE_FIELD = "openff-2.3.0.offxml"
ASHGC_MODEL = "openff-gnn-am1bcc-1.0.0.pt"


def main() -> None:
    force_field = ForceField(FORCE_FIELD)
    nagl_handler = force_field.get_parameter_handler("NAGLCharges")

    configured_model = str(nagl_handler.model_file)
    if configured_model != ASHGC_MODEL:
        raise RuntimeError(
            f"{FORCE_FIELD} loaded, but its NAGLCharges model is "
            f"{configured_model!r}, expected {ASHGC_MODEL!r}"
        )

    print(f"OpenFF force field: {FORCE_FIELD}")
    print(f"NAGL/AshGC model: {configured_model}")
    print("OpenFF 2.3.0 loads: PASS")


if __name__ == "__main__":
    main()
