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

"""Construct RBFE complex-leg transformations spanning every TYK2 ligand.

A minimum-spanning ligand network is built over the complete validation set.
Every edge is converted into an OpenFE transformation configured for AshGC and
OpenFF 2.3.0, validated, converted into a ProtocolDAG, and serialized for
inspection.
"""

import re
import shutil
from pathlib import Path

import openfe
from openff.units import unit
from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol
from openfe.protocols.openmm_utils.charge_generation import bulk_assign_partial_charges
from rdkit import Chem

ASHGC_MODEL = "openff-gnn-am1bcc-1.0.0.pt"
OPENFF_FORCE_FIELD = "openff-2.3.0"
LIGANDS = Path("tests/data/tyk2_ligands.sdf")
PROTEIN = Path("tests/data/tyk2_protein.pdb")
OUTPUT_DIR = Path("artifacts/tyk2_ashgc_openff230_transformations")
TOOLKIT_BACKEND = "rdkit"


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "ligand"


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


def build_network(ligands):
    mapper = openfe.LomapAtomMapper(max3d=1.0, element_change=False)
    return openfe.ligand_network_planning.generate_minimal_spanning_network(
        ligands=ligands,
        mappers=[mapper],
        scorer=openfe.lomap_scorers.default_lomap_score,
        progress=False,
        n_processes=1,
    )


def main() -> None:
    if not PROTEIN.is_file():
        raise FileNotFoundError(PROTEIN)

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
    network = build_network(charged)
    mappings = list(network.edges)

    if len(list(network.nodes)) != len(charged):
        raise RuntimeError("Not every TYK2 ligand is represented in the mapping network")

    protein = openfe.ProteinComponent.from_pdb_file(str(PROTEIN))
    solvent = openfe.SolventComponent()

    settings = RelativeHybridTopologyProtocol.default_settings()
    settings.forcefield_settings.small_molecule_forcefield = OPENFF_FORCE_FIELD
    settings.partial_charge_settings.partial_charge_method = "nagl"
    settings.partial_charge_settings.off_toolkit_backend = TOOLKIT_BACKEND
    settings.partial_charge_settings.number_of_conformers = None
    settings.partial_charge_settings.nagl_model = ASHGC_MODEL
    settings.solvation_settings.solvent_padding = 1.0 * unit.nanometer

    protocol = RelativeHybridTopologyProtocol(settings)

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    represented = set()
    transformation_count = 0

    for index, mapping in enumerate(mappings, start=1):
        represented.add(mapping.componentA)
        represented.add(mapping.componentB)

        system_a = openfe.ChemicalSystem(
            {
                "ligand": mapping.componentA,
                "solvent": solvent,
                "protein": protein,
            },
            name=f"{mapping.componentA.name}_complex",
        )
        system_b = openfe.ChemicalSystem(
            {
                "ligand": mapping.componentB,
                "solvent": solvent,
                "protein": protein,
            },
            name=f"{mapping.componentB.name}_complex",
        )

        protocol.validate(stateA=system_a, stateB=system_b, mapping=mapping)
        transformation = openfe.Transformation(
            stateA=system_a,
            stateB=system_b,
            mapping=mapping,
            protocol=protocol,
            name=(
                f"acme_tyk2_{mapping.componentA.name}_to_"
                f"{mapping.componentB.name}_ashgc_openff230"
            ),
        )

        dag = transformation.create()
        protocol_units = list(dag.protocol_units)
        if not protocol_units:
            raise RuntimeError(
                f"Transformation {mapping.componentA.name} -> "
                f"{mapping.componentB.name} created an empty ProtocolDAG"
            )

        filename = (
            f"{index:02d}_"
            f"{safe_name(mapping.componentA.name)}_to_"
            f"{safe_name(mapping.componentB.name)}.json"
        )
        output = OUTPUT_DIR / filename
        transformation.to_json(output)
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(f"Transformation serialization failed: {output}")

        transformation_count += 1
        print(
            f"{mapping.componentA.name} -> {mapping.componentB.name}: "
            f"protocol_units={len(protocol_units)}, output={output}"
        )

    missing = [ligand.name for ligand in charged if ligand not in represented]
    if missing:
        raise RuntimeError(f"Ligand(s) absent from transformations: {missing}")

    print(f"AshGC model: {ASHGC_MODEL}")
    print(f"OpenFF force field: {OPENFF_FORCE_FIELD}")
    print(f"Ligands represented: {len(charged)}")
    print(f"Transformations constructed: {transformation_count}")
    print("RBFE transformation construction: PASS")


if __name__ == "__main__":
    main()
