#!/usr/bin/env python3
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
