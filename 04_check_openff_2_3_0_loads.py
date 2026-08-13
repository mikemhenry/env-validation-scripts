#!/usr/bin/env python3
# Copyright (c) 2026 Open Molecular Software Foundation (OMSF)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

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
