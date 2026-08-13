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

"""Assign AshGC charges to every ligand in the TYK2 validation set."""

import math
from pathlib import Path

import openfe
from openff.units import unit
from openfe.protocols.openmm_utils.charge_generation import bulk_assign_partial_charges
from rdkit import Chem

ASHGC_MODEL = "openff-gnn-am1bcc-1.0.0.pt"
LIGANDS = Path("tests/data/tyk2_ligands.sdf")
TOOLKIT_BACKEND = "rdkit"


def load_ligands(path: Path) -> list[openfe.SmallMoleculeComponent]:
    if not path.is_file():
        raise FileNotFoundError(path)

    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    ligands = []

    for index, molecule in enumerate(supplier):
        if molecule is None:
            raise RuntimeError(f"RDKit could not load TYK2 ligand at SDF record {index}")
        ligands.append(openfe.SmallMoleculeComponent.from_rdkit(molecule))

    if not ligands:
        raise RuntimeError("The validation fixture contains no ligands")

    return ligands


def main() -> None:
    ligands = load_ligands(LIGANDS)

    charged = bulk_assign_partial_charges(
        molecules=ligands,
        overwrite=True,
        method="nagl",
        toolkit_backend=TOOLKIT_BACKEND,
        generate_n_conformers=None,
        nagl_model=ASHGC_MODEL,
        processors=1,
    )

    if len(charged) != len(ligands):
        raise RuntimeError(
            f"Charge generation returned {len(charged)} ligands for "
            f"{len(ligands)} input ligands"
        )

    for ligand in charged:
        molecule = ligand.to_openff()
        charges = molecule.partial_charges
        if charges is None:
            raise RuntimeError(f"No partial charges were assigned to {ligand.name}")

        charge_values = charges.m_as(unit.elementary_charge)
        if len(charge_values) != molecule.n_atoms:
            raise RuntimeError(
                f"Charge count for {ligand.name} does not match atom count"
            )
        if not all(math.isfinite(float(value)) for value in charge_values):
            raise RuntimeError(f"Non-finite AshGC charge found for {ligand.name}")

        net_partial = float(sum(charge_values))
        net_formal = float(
            sum(
                atom.formal_charge.m_as(unit.elementary_charge)
                for atom in molecule.atoms
            )
        )
        if abs(net_partial - net_formal) > 1.0e-4:
            raise RuntimeError(
                f"Charge sum mismatch for {ligand.name}: partial={net_partial}, "
                f"formal={net_formal}"
            )

        print(
            f"{ligand.name}: atoms={molecule.n_atoms}, "
            f"net_charge={net_partial:.6f} e"
        )

    print(f"Ligands charged: {len(charged)}")
    print(f"AshGC model: {ASHGC_MODEL}")
    print("AshGC ligand charging: PASS")


if __name__ == "__main__":
    main()
