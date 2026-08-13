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

"""Load every ligand in the fixed TYK2 validation set.

The acceptance criterion is intentionally all-or-nothing: every SDF record must
load successfully, and the fixture must contain at least two ligands so the
later RBFE mapping tests are meaningful.
"""

from pathlib import Path

import openfe
from rdkit import Chem

LIGANDS = Path("tests/data/tyk2_ligands.sdf")
# Require all the ligands to load
MINIMUM_LIGAND_COUNT = 10


def main() -> None:
    if not LIGANDS.is_file():
        raise FileNotFoundError(LIGANDS)

    supplier = Chem.SDMolSupplier(str(LIGANDS), removeHs=False)
    ligands = []
    invalid_records = []

    for index, molecule in enumerate(supplier):
        if molecule is None:
            invalid_records.append(index)
            continue
        ligands.append(openfe.SmallMoleculeComponent.from_rdkit(molecule))

    if invalid_records:
        raise RuntimeError(f"RDKit could not load SDF record(s): {invalid_records}")
    if len(ligands) < MINIMUM_LIGAND_COUNT:
        raise RuntimeError(
            f"Loaded {len(ligands)} ligands; expected at least {MINIMUM_LIGAND_COUNT}"
        )

    print(f"Ligand file: {LIGANDS}")
    print(f"Ligands loaded: {len(ligands)}")
    for ligand in ligands:
        print(f"  - {ligand.name}")
    print("TYK2 validation ligands load: PASS")


if __name__ == "__main__":
    main()
