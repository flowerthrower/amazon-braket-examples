"""Six-qubit H3+ model and trial from Delgado et al., arXiv:2106.13840, Table 1/Appendix A.

The equilateral STO-3G geometry below defines the model used with the matchgate-shadow
estimators in this example; the two double-excitation angles are optimised against the same
AFQMC Hamiltonian that the walkers propagate.
"""

import hashlib
from itertools import combinations

import numpy as np
import pennylane as qml
from openfermion import InteractionOperator, get_sparse_operator
from openfermion.chem.molecular_data import spinorb_from_spatial
from pyscf import fci, gto
from scipy.optimize import minimize

from afqmc.utils.chemical_preparation import chemistry_preparation

NUM_QUBITS = 6
NUM_ELECTRONS = 2
EXCITATION_WIRES = ((0, 1, 2, 3), (0, 1, 4, 5))
BOND_LENGTH_ANGSTROM = 0.986


def build_chemistry(mo_coeff=None):
    """Build the full STO-3G Hamiltonian, replaying saved MOs during propagation."""
    d = BOND_LENGTH_ANGSTROM
    geometry = [["H", [0.0, 0.0, 0.0]], ["H", [d, 0.0, 0.0]],
                ["H", [d / 2, np.sqrt(3) * d / 2, 0.0]]]
    mol = gto.M(atom=geometry, basis="sto-3g", unit="Angstrom", spin=0, charge=1, verbose=0)
    hf = mol.RHF()
    hf.conv_tol = 1e-12
    hf.kernel()
    if not hf.converged:
        raise RuntimeError("H3+ RHF did not converge")
    if mo_coeff is None:
        # Fix each MO's arbitrary sign before deriving trial or AFQMC integrals.
        dominant = np.argmax(np.abs(hf.mo_coeff), axis=0)
        hf.mo_coeff *= np.sign(hf.mo_coeff[dominant, np.arange(hf.mo_coeff.shape[1])])
    else:
        saved = np.asarray(mo_coeff, dtype=float)
        if saved.shape != (3, 3) or not np.all(np.isfinite(saved)):
            raise ValueError("Saved H3+ MO coefficients must be a finite 3-by-3 matrix")
        if not np.allclose(saved.T @ hf.get_ovlp() @ saved, np.eye(3), atol=1e-9, rtol=0):
            raise ValueError("Saved H3+ MOs are not orthonormal in this geometry and basis")
        hf.mo_coeff = saved
    prop = chemistry_preparation(mol, hf)
    reference, _ = fci.direct_spin1.kernel(
        prop.h1e, prop.eri.transpose(0, 3, 1, 2), 3, (1, 1),
        ecore=prop.nuclear_repulsion, tol=1e-12,
    )
    metadata = {
        "molecule": "H3+", "basis": "sto-3g", "geometry_angstrom": geometry,
        "charge": 1, "spin": 0, "bond_length_angstrom": d, "bond_angle_degrees": 60.0,
        "active_orbitals_1based": [1, 2, 3], "active_electrons": [1, 1],
        "num_qubits": NUM_QUBITS, "spin_orbital_order": "interleaved_alpha_beta",
        "hartree_fock_energy_hartree": float(hf.e_tot),
        "reference_energy_hartree": float(reference),
        "core_energy_hartree": float(prop.nuclear_repulsion),
        "mo_coeff_sha256": hashlib.sha256(np.asarray(hf.mo_coeff, dtype="<f8").tobytes()).hexdigest(),
        "mo_coeff": hf.mo_coeff.tolist(),
        "trial_source": "https://arxiv.org/html/2106.13840v2#A1",
    }
    return prop, metadata


def prepare_trial(angles, vacuum_reference=True):
    """Prepare (vacuum + trial)/sqrt(2), or just the two-electron trial."""
    if len(angles) != len(EXCITATION_WIRES):
        raise ValueError("H3+ trial requires two angles")
    if vacuum_reference:
        qml.Hadamard(wires=0)
        qml.CNOT(wires=(0, 1))
    else:
        qml.PauliX(wires=0)
        qml.PauliX(wires=1)
    for angle, wires in zip(angles, EXCITATION_WIRES, strict=True):
        qml.DoubleExcitation(angle, wires=wires)


def optimize_trial(prop, reference_energy, *, one_step=False):
    """Optimize the excitation trial against the same AFQMC Hamiltonian."""
    h1, h2 = spinorb_from_spatial(prop.h1e, prop.eri)
    hamiltonian = get_sparse_operator(InteractionOperator(prop.nuclear_repulsion, h1, h2 / 2))
    device = qml.device("default.qubit", wires=NUM_QUBITS)

    @qml.qnode(device)
    def state(angles):
        prepare_trial(angles, vacuum_reference=False)
        return qml.state()

    def energy(angles):
        psi = np.asarray(state(angles))
        return float(np.vdot(psi, hamiltonian @ psi).real)

    result = minimize(energy, np.zeros(len(EXCITATION_WIRES)), method="BFGS", jac="3-point",
                      options={"gtol": 1e-8, "maxiter": 1 if one_step else 200})
    if not result.success and not (one_step and result.nit == 1 and result.status == 1):
        raise RuntimeError(f"Trial optimization failed: {result.message}")
    # Diagonalize only the fixed-alpha/beta sector to check the
    # PySCF-to-Jordan-Wigner conversion and evaluate fidelity, never a full unitary.
    indices = sorted(sum(1 << (NUM_QUBITS - 1 - wire) for wire in (*alpha, *beta))
                     for alpha in combinations(range(0, NUM_QUBITS, 2), NUM_ELECTRONS // 2)
                     for beta in combinations(range(1, NUM_QUBITS, 2), NUM_ELECTRONS // 2))
    energies, vectors = np.linalg.eigh(hamiltonian[indices, :][:, indices].toarray())
    if not np.isclose(energies[0], reference_energy, atol=1e-9, rtol=0):
        raise ValueError("Trial Hamiltonian does not match the AFQMC CASCI reference")
    psi = np.asarray(state(result.x))
    fidelity = float(abs(np.vdot(vectors[:, 0], psi[indices])) ** 2)
    return {
        "angles": result.x.tolist(), "excitation_wires": [list(wires) for wires in EXCITATION_WIRES],
        "trial_energy_hartree": float(result.fun),
        "trial_error_hartree": float(result.fun - reference_energy),
        "reference_fidelity": fidelity, "optimizer": "scipy.optimize.minimize:BFGS",
        "optimizer_success": bool(result.success), "optimizer_iterations": int(result.nit),
    }
