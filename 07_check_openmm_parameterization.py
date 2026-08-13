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

"""Parameterize every TYK2 ligand into an OpenMM System with OpenFF 2.3.0.

This isolates the OpenFF -> OpenMM parameterization path from the longer OpenFE
RBFE execution test. OpenFF 2.3.0 itself specifies the AshGC NAGL charge model.
"""

from pathlib import Path

import openmm
import openfe
from openff.toolkit import ForceField, Topology
from rdkit import Chem

FORCE_FIELD = "openff-2.3.0.offxml"
ASHGC_MODEL = "openff-gnn-am1bcc-1.0.0.pt"
LIGANDS = Path("tests/data/tyk2_ligands.sdf")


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
    force_field = ForceField(FORCE_FIELD)
    nagl_handler = force_field.get_parameter_handler("NAGLCharges")
    if str(nagl_handler.model_file) != ASHGC_MODEL:
        raise RuntimeError(
            f"{FORCE_FIELD} is not using the expected AshGC model {ASHGC_MODEL}"
        )

    ligands = load_ligands(LIGANDS)

    for component in ligands:
        molecule = component.to_openff()
        topology = Topology.from_molecules([molecule])
        system = force_field.create_openmm_system(topology)

        if not isinstance(system, openmm.System):
            raise RuntimeError(
                f"Parameterization of {component.name} did not return an OpenMM System"
            )
        if system.getNumParticles() != molecule.n_atoms:
            raise RuntimeError(
                f"Particle mismatch for {component.name}: "
                f"system={system.getNumParticles()}, molecule={molecule.n_atoms}"
            )

        force_names = [force.__class__.__name__ for force in system.getForces()]
        if "NonbondedForce" not in force_names:
            raise RuntimeError(f"No NonbondedForce generated for {component.name}")

        print(
            f"{component.name}: particles={system.getNumParticles()}, "
            f"forces={','.join(force_names)}"
        )

    print(f"Ligands parameterized: {len(ligands)}")
    print(f"OpenFF force field: {FORCE_FIELD}")
    print(f"AshGC model: {ASHGC_MODEL}")
    print("OpenMM parameterization: PASS")


if __name__ == "__main__":
    main()
