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

"""Run short OpenFE TYK2 RBFE smoke calculations spanning every ligand.

This is an infrastructure/execution test, not a scientifically converged free
energy calculation. A minimum-spanning network is built over every TYK2 ligand
and every edge is executed, so every ligand participates in at least one
successful RBFE calculation.

Set OPENMM_COMPUTE_PLATFORM to pin the OpenMM platform used by OpenFE, for
example CPU or CUDA. If unset, OpenFE/OpenMM selects an available platform.
"""

import os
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
WORK_DIR = Path("artifacts/short_rbfe")
TOOLKIT_BACKEND = "rdkit"
COMPUTE_PLATFORM = os.environ.get("OPENMM_COMPUTE_PLATFORM")

# These were the previous CLI defaults and remain intentionally small because
# this job is a weekly execution smoke test, not a converged RBFE calculation.
LAMBDA_WINDOWS = 3
MINIMIZATION_STEPS = 500
EQUILIBRATION_LENGTH = 5.0 * unit.picosecond
PRODUCTION_LENGTH = 10.0 * unit.picosecond
TIME_PER_ITERATION = 1.0 * unit.picosecond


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
    settings.protocol_repeats = 1
    settings.forcefield_settings.small_molecule_forcefield = OPENFF_FORCE_FIELD
    settings.partial_charge_settings.partial_charge_method = "nagl"
    settings.partial_charge_settings.off_toolkit_backend = TOOLKIT_BACKEND
    settings.partial_charge_settings.number_of_conformers = None
    settings.partial_charge_settings.nagl_model = ASHGC_MODEL
    settings.solvation_settings.solvent_padding = 1.0 * unit.nanometer

    settings.lambda_settings.lambda_windows = LAMBDA_WINDOWS
    settings.simulation_settings.n_replicas = LAMBDA_WINDOWS
    settings.simulation_settings.minimization_steps = MINIMIZATION_STEPS
    settings.simulation_settings.equilibration_length = EQUILIBRATION_LENGTH
    settings.simulation_settings.production_length = PRODUCTION_LENGTH
    settings.simulation_settings.time_per_iteration = TIME_PER_ITERATION
    settings.engine_settings.compute_platform = COMPUTE_PLATFORM

    protocol = RelativeHybridTopologyProtocol(settings)

    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    represented = set()
    successful_edges = 0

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
                f"{mapping.componentB.name}_short_rbfe"
            ),
        )
        dag = transformation.create()

        edge_dir = WORK_DIR / f"edge_{index:02d}"
        shared = edge_dir / "shared"
        scratch = edge_dir / "scratch"
        shared.mkdir(parents=True, exist_ok=True)
        scratch.mkdir(parents=True, exist_ok=True)

        result = openfe.execute_DAG(
            dag,
            shared_basedir=shared,
            scratch_basedir=scratch,
            keep_shared=True,
            keep_scratch=False,
            raise_error=True,
        )
        if not result.ok():
            raise RuntimeError(
                f"RBFE ProtocolDAG failed for {mapping.componentA.name} -> "
                f"{mapping.componentB.name} with "
                f"{len(result.protocol_unit_failures)} failure(s)"
            )

        successful_edges += 1
        print(
            f"{mapping.componentA.name} -> {mapping.componentB.name}: "
            f"successful_protocol_units={len(result.protocol_unit_successes)}"
        )

    missing = [ligand.name for ligand in charged if ligand not in represented]
    if missing:
        raise RuntimeError(f"Ligand(s) absent from successful RBFE network: {missing}")

    print(f"AshGC model: {ASHGC_MODEL}")
    print(f"OpenFF force field: {OPENFF_FORCE_FIELD}")
    print(f"Compute platform: {COMPUTE_PLATFORM or 'automatic'}")
    print(f"Lambda windows / replicas: {LAMBDA_WINDOWS}")
    print(f"Equilibration: {EQUILIBRATION_LENGTH}")
    print(f"Production: {PRODUCTION_LENGTH}")
    print(f"Ligands represented: {len(charged)}")
    print(f"Successful RBFE edges: {successful_edges}")
    print(f"Work directory: {WORK_DIR}")
    print("Short RBFE execution: PASS")


if __name__ == "__main__":
    main()
