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

"""Build a LoMap minimum-spanning network covering every TYK2 ligand.

Every ligand must be present in the resulting connected network. This is more
appropriate for an RBFE acceptance fixture than requiring every possible ligand
pair to map directly.
"""

from pathlib import Path

import openfe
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

    if len(ligands) < 2:
        raise RuntimeError("The validation fixture must contain at least two ligands")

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

    mapper = openfe.LomapAtomMapper(max3d=1.0, element_change=False)
    scorer = openfe.lomap_scorers.default_lomap_score
    network = openfe.ligand_network_planning.generate_minimal_spanning_network(
        ligands=charged,
        mappers=[mapper],
        scorer=scorer,
        progress=False,
        n_processes=1,
    )

    nodes = list(network.nodes)
    mappings = list(network.edges)

    if len(nodes) != len(charged):
        raise RuntimeError(
            f"Mapping network contains {len(nodes)} ligands; expected {len(charged)}"
        )
    if len(mappings) != len(charged) - 1:
        raise RuntimeError(
            f"Minimum-spanning network contains {len(mappings)} mappings; "
            f"expected {len(charged) - 1}"
        )

    represented = set()
    for mapping in mappings:
        mapped_atoms = len(mapping.componentA_to_componentB)
        if mapped_atoms == 0:
            raise RuntimeError(
                f"Empty atom mapping for {mapping.componentA.name} -> "
                f"{mapping.componentB.name}"
            )

        score = float(openfe.lomap_scorers.default_lomap_score(mapping))
        if not 0.0 <= score <= 1.0:
            raise RuntimeError(
                f"Unexpected LoMap score for {mapping.componentA.name} -> "
                f"{mapping.componentB.name}: {score}"
            )

        represented.add(mapping.componentA)
        represented.add(mapping.componentB)
        print(
            f"{mapping.componentA.name} -> {mapping.componentB.name}: "
            f"mapped_atoms={mapped_atoms}, score={score:.6f}"
        )

    missing = [ligand.name for ligand in charged if ligand not in represented]
    if missing:
        raise RuntimeError(f"Ligand(s) absent from mapping network: {missing}")

    print(f"Ligands mapped: {len(charged)}")
    print(f"Network mappings: {len(mappings)}")
    print("Ligand mapping: PASS")


if __name__ == "__main__":
    main()
