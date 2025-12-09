import numpy as np

# =======================
# Pauli matrices and utils
# =======================

def paulis():
    sx = np.array([[0, 1],
                   [1, 0]], dtype=complex)
    sy = np.array([[0, -1j],
                   [1j, 0]], dtype=complex)
    sz = np.array([[1, 0],
                   [0, -1]], dtype=complex)
    id2 = np.eye(2, dtype=complex)
    return sx, sy, sz, id2

sx, sy, sz, id2 = paulis()


# =======================
# σ operators for N qubits
# =======================

def build_sigma_operators(N):
    """
    Build σ_i^x, σ_i^y, σ_i^z for i = 0..N-1
    as full 2^N x 2^N matrices.
    """
    sx_list, sy_list, sz_list = [], [], []
    for site in range(N):
        opx = np.array([[1]], dtype=complex)
        opy = np.array([[1]], dtype=complex)
        opz = np.array([[1]], dtype=complex)
        for k in range(N):
            if k == site:
                opx = np.kron(opx, sx)
                opy = np.kron(opy, sy)
                opz = np.kron(opz, sz)
            else:
                opx = np.kron(opx, id2)
                opy = np.kron(opy, id2)
                opz = np.kron(opz, id2)
        sx_list.append(opx)
        sy_list.append(opy)
        sz_list.append(opz)
    return sx_list, sy_list, sz_list


# =======================
# N-qubit Hamiltonian
# =======================

def build_N_qubit_H(N, J_matrix, B0=(0.0, 0.0, 1.0), noise=None):
    """
    N-qubit Heisenberg Hamiltonian with local fields and noise:

        H = sum_{i<j} J_ij S_i · S_j
          + (1/2) sum_i (B0 + noise_i) · σ_i

    with S_i = σ_i / 2, so
        S_i·S_j = (1/4) (σ_i^x σ_j^x + σ_i^y σ_j^y + σ_i^z σ_j^z)

    Args
    ----
    N        : number of qubits (spins)
    J_matrix : (N,N) symmetric array, J_ij = exchange coupling
    B0       : base field (Bx0, By0, Bz0)
    noise    : (N,3) array of noise vectors per site (δBx, δBy, δBz).
               If None, taken as zero.

    Returns
    -------
    H : (2^N, 2^N) complex ndarray
    """
    B0 = np.asarray(B0, dtype=float)

    if noise is None:
        noise = np.zeros((N, 3), dtype=float)
    noise = np.asarray(noise, dtype=float)
    assert noise.shape == (N, 3)

    J = np.asarray(J_matrix, dtype=float)
    assert J.shape == (N, N)

    dim = 2 ** N
    H = np.zeros((dim, dim), dtype=complex)

    sx_list, sy_list, sz_list = build_sigma_operators(N)

    # Exchange terms: J_ij S_i·S_j = (J_ij/4) σ_i·σ_j
    for i in range(N):
        for j in range(i + 1, N):
            if J[i, j] != 0.0:
                H += (J[i, j] / 4.0) * (
                    sx_list[i] @ sx_list[j]
                    + sy_list[i] @ sy_list[j]
                    + sz_list[i] @ sz_list[j]
                )

    # Local fields + noise: (1/2)(B0 + noise_i) · σ_i
    for i in range(N):
        B_eff = B0 + noise[i]
        H += 0.5 * (
            B_eff[0] * sx_list[i]
            + B_eff[1] * sy_list[i]
            + B_eff[2] * sz_list[i]
        )

    return H


# =======================
# Variational ansatz ψ
# =======================

def psi_from_params(a, b):
    """
    Variational wavefunction ψ defined directly in computational basis.

    Basis states are indexed by k = 0..2^N-1 (binary encoding of spins).
    For each basis state:

        ψ_k = exp(a_k + i b_k)

    a, b are real vectors of length dim = 2^N.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.exp(a + 1j * b)


def probabilities(psi, eps=1e-12):
    """
    P(σ_k) = |ψ_k|^2 / ||ψ||^2.
    """
    norm2 = np.vdot(psi, psi).real
    if norm2 <= eps:
        raise ValueError("Non-positive norm^2 for wavefunction.")
    p = np.abs(psi) ** 2 / norm2
    return p, norm2


# =======================
# Energy and local energies
# =======================

def exact_energy(H, a, b):
    """
    E = ⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩ for given parameters (a, b).
    """
    psi = psi_from_params(a, b)
    num = np.vdot(psi, H @ psi)
    den = np.vdot(psi, psi)
    return (num / den).real


def local_energies(H, psi, eps=1e-12):
    """
    Local energy for each basis configuration k:

        E_loc(k) = (H ψ)_k / ψ_k

    For ψ_k ~ 0 we set E_loc(k) = 0, which is safe because
    those states carry negligible weight in P(σ).
    """
    Hpsi = H @ psi
    dim = len(psi)
    E_loc = np.zeros(dim, dtype=complex)
    for k in range(dim):
        if abs(psi[k]) < eps:
            E_loc[k] = 0.0
        else:
            E_loc[k] = Hpsi[k] / psi[k]
    return E_loc


# =======================
# VQMC-style energy & gradient
# =======================

def energy_and_gradient(H, a, b, eps=1e-12):
    """
    Compute energy and gradient using exact VQMC formulas:

        E = ⟨E_loc⟩ = sum_k P_k E_loc(k)
        grad_θ = 2 Re ⟨ (E_loc - E) O_θ* ⟩

    with O_θ(σ_k) = ∂ log ψ_k / ∂θ.

    Here:
        ψ_k = exp(a_k + i b_k)
        log ψ_k = a_k + i b_k

        O_{a_k}(σ_j) = δ_{kj}
        O_{b_k}(σ_j) = i δ_{kj}
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    psi = psi_from_params(a, b)
    p, _ = probabilities(psi, eps)
    E_loc = local_energies(H, psi, eps)
    E = (p * E_loc).sum().real

    dim = len(psi)
    dE_da = np.zeros_like(a)
    dE_db = np.zeros_like(b)

    for k in range(dim):
        if p[k] < eps:
            continue
        deltaE = E_loc[k] - E
        # O_{a_k} = 1  ⇒  O* = 1
        dE_da[k] += 2 * np.real(p[k] * deltaE * 1.0)
        # O_{b_k} = i  ⇒  O* = -i
        dE_db[k] += 2 * np.real(p[k] * deltaE * (-1j))

    return E, dE_da, dE_db


# =======================
# Adam optimizer
# =======================

def train_variational_adam(
    H,
    num_steps=2000,
    lr=0.05,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
    seed=0,
    verbose=True,
):
    """
    Train variational parameters (a, b) with Adam to minimize energy.
    """
    rng = np.random.default_rng(seed)
    dim = H.shape[0]

    a = rng.normal(scale=0.1, size=dim)
    b = rng.normal(scale=0.1, size=dim)

    ma = np.zeros_like(a); va = np.zeros_like(a)
    mb = np.zeros_like(b); vb = np.zeros_like(b)

    E_history = []

    for t in range(1, num_steps + 1):
        E, g_a, g_b = energy_and_gradient(H, a, b)

        # Adam update for a
        ma = beta1 * ma + (1 - beta1) * g_a
        va = beta2 * va + (1 - beta2) * (g_a ** 2)
        ma_hat = ma / (1 - beta1 ** t)
        va_hat = va / (1 - beta2 ** t)
        a -= lr * ma_hat / (np.sqrt(va_hat) + eps)

        # Adam update for b
        mb = beta1 * mb + (1 - beta1) * g_b
        vb = beta2 * vb + (1 - beta2) * (g_b ** 2)
        mb_hat = mb / (1 - beta1 ** t)
        vb_hat = vb / (1 - beta2 ** t)
        b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

        E_history.append(E)

        if verbose and t % max(1, num_steps // 10) == 0:
            print(f"step {t:5d}, E = {E:.9f}")

    return a, b, np.array(E_history)


# =======================
# Finite-difference gradient check
# =======================

def finite_diff_grad(H, a, b, h=1e-6):
    """
    Finite-difference gradient of exact energy for sanity check.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    dim = len(a)
    g_a_fd = np.zeros_like(a)
    g_b_fd = np.zeros_like(b)

    base = exact_energy(H, a, b)

    for k in range(dim):
        a2 = a.copy(); a2[k] += h
        g_a_fd[k] = (exact_energy(H, a2, b) - base) / h

        b2 = b.copy(); b2[k] += h
        g_b_fd[k] = (exact_energy(H, a, b2) - base) / h

    return g_a_fd, g_b_fd


# =======================
# Example usage
# =======================

if __name__ == "__main__":
    # Choose system size
    N = 3  # try N=2,3,4... but beware dim = 2^N

    # Exchange couplings: simple open chain with J = 1 between neighbors
    J = np.zeros((N, N))
    for i in range(N - 1):
        J[i, i + 1] = 1.0
        J[i + 1, i] = 1.0  # symmetric

    # Static field along z
    B0 = (0.0, 0.0, 1.0)

    # Example noise: here zero; replace with any (N,3) array
    noise = np.zeros((N, 3))
    # e.g. random small noise:
    # rng = np.random.default_rng(0)
    # noise = 0.1 * rng.normal(size=(N, 3))

    # Build Hamiltonian
    H = build_N_qubit_H(N, J, B0=B0, noise=noise)
    print(f"Hamiltonian shape: {H.shape}")

    # Exact diagonalization
    evals, evecs = np.linalg.eigh(H)
    E_gs = evals[0]
    print("Exact eigenvalues:", np.round(evals, 9))
    print("Exact ground-state energy:", E_gs)

    # Train variational ansatz
    a_opt, b_opt, E_hist = train_variational_adam(
        H,
        num_steps=4000,
        lr=0.05,
        seed=0,
        verbose=True,
    )
    E_var = E_hist[-1]
    print("\nFinal variational energy:", E_var)
    print("Energy difference (E_var - E_gs):", E_var - E_gs)

    # Gradient check at optimum (only do this for small N)
    E_final, g_a, g_b = energy_and_gradient(H, a_opt, b_opt)
    g_a_fd, g_b_fd = finite_diff_grad(H, a_opt, b_opt)

    print("\nGradient check at optimum:")
    print("max |grad_a - fd_grad_a|:", np.max(np.abs(g_a - g_a_fd)))
    print("max |grad_b - fd_grad_b|:", np.max(np.abs(g_b - g_b_fd)))
