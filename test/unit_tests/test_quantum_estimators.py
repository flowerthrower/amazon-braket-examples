import sys
from itertools import combinations, product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from openfermion import FermionOperator, get_sparse_operator
from pyscf import gto


def test_local_estimators_match_fock_space():
    example = Path(__file__).resolve().parents[2] / "examples/hybrid_quantum_algorithms"
    with patch.object(sys, "path", [str(example / "Quantum_Monte_Carlo_Chemistry"), *sys.path]):
        from afqmc.trial_wavefunction.quantum_ovlp import QTrial
        from afqmc.utils.chemical_preparation import chemistry_preparation

    def statevector(phi):
        n, electrons = phi.shape
        state = np.zeros(2**n, dtype=complex)
        for occupied in combinations(range(n), electrons):
            index = sum(1 << (n - 1 - q) for q in occupied)
            state[index] = np.linalg.det(phi[list(occupied)])
        return state

    rng = np.random.default_rng(6)
    for electrons in (2, 4):
        mol = gto.M(
            atom=[("H", (0, 0, i * 0.9)) for i in range(electrons)],
            basis="sto-3g",
            verbose=0,
        )
        prop = chemistry_preparation(mol, mol.RHF().run())
        n = 2 * prop.nbasis
        occupations = list(combinations(range(n), electrons))
        indices = [sum(1 << (n - 1 - q) for q in occupied) for occupied in occupations]

        trial_state = np.zeros(2**n, dtype=complex)
        for index, occupied in zip(indices, occupations, strict=True):
            if sum(q % 2 for q in occupied) == electrons // 2:
                trial_state[index] = rng.normal() + 1j * rng.normal()
        trial_state /= np.linalg.norm(trial_state)

        hamiltonian = FermionOperator()
        for p, q, spin in product(range(prop.nbasis), range(prop.nbasis), range(2)):
            hamiltonian += FermionOperator(((2 * p + spin, 1), (2 * q + spin, 0)), prop.h1e[p, q])
        chemist_eri = prop.eri.transpose(0, 3, 1, 2)
        for p, q, r, s in product(range(prop.nbasis), repeat=4):
            for sigma, tau in product(range(2), repeat=2):
                hamiltonian += FermionOperator(
                    ((2 * p + sigma, 1), (2 * r + tau, 1), (2 * s + tau, 0), (2 * q + sigma, 0)),
                    0.5 * chemist_eri[p, q, r, s],
                )
        hamiltonian = get_sparse_operator(hamiltonian, n_qubits=n)

        trial = QTrial(prop, {})
        # Exact overlaps isolate the local estimators from finite-shadow sampling noise.
        trial.compute_ovlp = lambda phi, trial_state=trial_state: np.vdot(
            trial_state, statevector(phi)
        )
        for complex_walker in (False, True):
            matrix = rng.normal(size=(prop.nbasis, prop.nbasis))
            if complex_walker:
                matrix = matrix + 1j * rng.normal(size=matrix.shape)
            rotation, _ = np.linalg.qr(matrix)
            walker = np.kron(rotation[:, : electrons // 2], np.eye(2))
            state = statevector(walker)
            overlap = trial.compute_ovlp(walker)
            energy, overlaps = trial.compute_local_energy(walker, overlap)
            np.testing.assert_allclose(
                energy,
                np.vdot(trial_state, hamiltonian @ state),
                atol=1e-10,
                rtol=0,
                err_msg=f"{electrons} electrons, complex walker: {complex_walker}",
            )

            observed = trial.compute_one_body_local(walker, prop.L_gamma, overlap, overlaps)
            expected = []
            for one_body in prop.L_gamma:
                operator = FermionOperator()
                for p, q in product(range(n), repeat=2):
                    operator += FermionOperator(((p, 1), (q, 0)), one_body[p, q])
                expected.append(
                    np.vdot(trial_state, get_sparse_operator(operator, n_qubits=n) @ state)
                    / overlap
                )
            np.testing.assert_allclose(observed, expected, atol=1e-10, rtol=0)
        assert len(trial.double_excitations) == (1 if electrons == 2 else 18)
