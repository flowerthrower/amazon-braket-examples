import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest


def test_h3plus_model_and_one_step_trial():
    example = Path(__file__).resolve().parents[2] / "examples/hybrid_quantum_algorithms"
    with patch.object(sys, "path", [str(example / "Quantum_Monte_Carlo_Chemistry"), *sys.path]):
        from afqmc import h3plus

    prop, molecule = h3plus.build_chemistry()
    assert (prop.nbasis, prop.nup, prop.ndown) == (3, 1, 1)
    assert molecule["num_qubits"] == 6
    reference = molecule["reference_energy_hartree"]
    assert reference == pytest.approx(-1.2744375629, abs=1e-8)
    assert molecule["hartree_fock_energy_hartree"] - reference == pytest.approx(0.0278991786, abs=1e-8)

    # Saved orbitals must rebuild the identical Hamiltonian for propagation.
    replayed, again = h3plus.build_chemistry(mo_coeff=molecule["mo_coeff"])
    assert again["mo_coeff_sha256"] == molecule["mo_coeff_sha256"]
    assert np.array_equal(replayed.h1e, prop.h1e) and np.array_equal(replayed.eri, prop.eri)
    with pytest.raises(ValueError, match="orthonormal"):
        h3plus.build_chemistry(mo_coeff=np.eye(3))

    trial = h3plus.optimize_trial(prop, reference, one_step=True)
    assert trial["optimizer_iterations"] == 1
    assert trial["angles"] == pytest.approx([0.1440004899, 0.1440004899], abs=1e-7)
    assert trial["trial_error_hartree"] == pytest.approx(1.78831e-3, abs=1e-7)
    assert trial["reference_fidelity"] == pytest.approx(0.99881913, abs=1e-7)

    converged = h3plus.optimize_trial(prop, reference)
    assert converged["optimizer_success"]
    assert abs(converged["trial_error_hartree"]) < 1e-9
