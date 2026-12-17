# coding=utf-8

"""
@author: Nicolas Levasseur

File calculating the mean number entanglement according to the dimension of the total
Hilbert space. The system is bipartite, and so the number entanglement is calculated
accross a wide range of separable density matrices.
"""

import sys

from collections import defaultdict

import numpy as np

import matplotlib.pyplot as plt

from scipy.linalg import logm
from scipy.stats import chi

SQRT_2_OVER_2 = np.sqrt(2.0) / 2.0


rng = np.random.default_rng()


def ket_bra(vector):
    """
    Computes the ket bra product of a complex vector state.

    @param vector: 1D numpy array representing the ket vector of a quantum state.

    @return: The ket bra product of a complex vector state.
    """
    return np.outer(vector, vector.conj())


def random_pure_state(dim):
    """
    Generates a random density matrix representing a pure state.

    @param dim: Dimension of the Hilbert space the pure state acts upon.

    @return: A 2D numpy array representing a pure state density matrix.
    """
    # The state vectors can be generated from either one of these two methods:
    # state_vector = rng.uniform(-1.0, 1.0, (dim, 2))
    state_vector = rng.normal(0.0, SQRT_2_OVER_2, (dim, 2))

    state_vector = np.float64(state_vector)
    state_vector = state_vector.view(np.complex128)
    state_vector /= np.linalg.norm(state_vector)

    return ket_bra(state_vector)


def separable_state_basis(dim_a, dim_b):
    """
    Generates a random complete "basis" for a separable state acting on a bipartite
    Hilbert space. The term "basis" is used here in reference to a vector space basis,
    which is a set of vectors that can generate any member of a vector space by a linear
    combination. Here, the "basis" can generate any separable state acting on the
    bipartite Hilbert space by a convex combination instead of a linear one.

    @param dim_a: Dimension of the first subsystem Hilbert space.
    @param dim_b: Dimension of the second subsystem Hilbert space.

    @return: A list of `(dim_a * dim_b)**2` 2D numpy array that can generate any
        separable state acting on the bipartite Hilbert space by a convex combination.

    Notes
    -----
    This function uses Caratheodory's theorem to create a set of states that can be
    combined in a convex manner to create any separable state. We know that a separable
    state can be written as the convex combination of product states, and so that makes
    the set of separable states a convex set. The size of this set is determined by the
    fact that the separable states are a subset of Hermitian `dim_a * dim_b` matrices
    with trace 1, which gives a real dimension of `(dim_a * dim_b)**2 - 1`.
    Caratheodory's theorem states that any member of a convex set of size D can be
    written as a convex combination of at most D + 1 extremal points of the set. The
    extremal points of the set of separable states are pure product states, and so we
    need to get `(dim_a * dim_b)**2` of those to be able to generate any separable
    state.
    """
    dim_total = dim_a * dim_b
    basis_size = dim_total * dim_total

    basis = [np.array([])] * basis_size

    i = 0
    while i < basis_size:
        # There is no check here that all separable states are unique (even though it is
        # technically required), because the code is slowed down a lot by a check of
        # this kind and because the odds of this happening are astronomically low.
        pure_state_a = random_pure_state(dim_a)
        pure_state_b = random_pure_state(dim_b)
        pure_state = np.kron(pure_state_a, pure_state_b)

        basis[i] = pure_state

        i += 1

    return basis


def random_separable_state(dim_a, dim_b):
    """
    Generates a random separable state by using a convex combination of states from a
    given "basis".

    @param dim_a: Dimension of the first subsystem Hilbert space.
    @param dim_b: Dimension of the second subsystem Hilbert space.

    @return: A 2D numpy array representing the density matrix of a random separable
        state.
    """
    basis = separable_state_basis(dim_a, dim_b)

    basis_size = len(basis)

    weights = rng.uniform(0.0, 1.0, basis_size)
    weights = weights.astype(np.float64)
    weights /= np.sum(weights)

    state = np.zeros_like(basis[0])
    for weight, density_matrix in zip(weights, basis):
        state += weight * density_matrix

    return state


def number_operator(dim):
    """
    Generates a number operator of the given dimension. This number operator corresponds
    to a site that can be occupied up to `dim - 1` times by increments of 1 each time.

    @param dim: Dimension of the generated matrix.

    @return: A 2D numpy array representing the matrix form of a number operator.
    """
    matrix = np.zeros((dim, dim))

    for i in range(dim):
        matrix[i][i] = i + 1

    return matrix


def qubit_number_operator(dim):
    """
    Generates a number operator of the given dimension. This number operator corresponds
    to a system with `sqrt(dim)` qubits.

    @param dim: Dimension of the generated matrix. Should be a power of two.

    @return: A 2D numpy array representing the matrix form of a number operator.
    """
    matrix = np.zeros((dim, dim))

    for i in range(dim):
        matrix[i][i] = int.bit_count(i)

    return matrix


def separable_operator(operator_function, dim_a, dim_b, add=False):
    """
    Generates two operators acting on two different Hilbert spaces and combines them
    into a single operator acting on both Hilbert spaces.

    @param operator_function: Function used to generate the two operators that will
        compose the final one.
    @param dim_a: Dimension of the first subsystem.
    @param dim_b: Dimension of the second subsystem.
    @param add: If True, the combined operator is the sum of the two operators acting on
        their respective subsystem. If False, the combined operator is the tensor product
        of the two operators.

    @return: A 2D numpy array representing the matrix form of the combined operator.
    """
    operator_a = operator_function(dim_a)
    operator_b = operator_function(dim_b)

    if not add:
        operator = np.kron(operator_a, operator_b)

    operator_a = np.kron(operator_a, np.eye(dim_b, dtype=np.float64))
    operator_b = np.kron(np.eye(dim_a, dtype=np.float64), operator_b)

    if add:
        operator = operator_a + operator_b

    return operator, operator_a, operator_b


def random_state(dim):
    """
    Generates a random density matrix.

    @param dim: Dimension of the Hilbert space the state acts upon.

    @return: A 2D numpy array representing a density matrix.
    """
    random = (
        np.random.normal(0, 1, (dim, dim)) + 1j * np.random.normal(0, 1, (dim, dim))
    ) / np.sqrt(2)

    random = random @ random.conj().T

    return random / np.trace(random)


def operator_nxn(dim, charge_size):
    """
    Generates a diagonal operator with charge sectors of size
    `charge_size x charge_size`.

    @param dim: Dimension of the Hilbert space the operator acts upon.
    @param charge_size: Size of the charge sectors.

    @return: A 2D numpy array representing the operator.
    """
    diag = np.arange(1, (dim // charge_size) + 1, dtype=np.float64)

    operator = np.zeros((dim, dim), dtype=np.float64)

    i = 0
    for el in diag:
        for _ in range(charge_size):
            operator[i][i] = el
            i += 1

    return operator


def find_charge_sectors(operator):
    """
    Finds the charge sectors of a given diagonal `operator`.

    @param operator: A 2D array representing the matrix form of a diagonal operator.

    @return: A dictionary containing each eigenvalues of the `operator` as keys, each
        associated with an array containing every positions corresponding to that
        eigenvalue in the operator.
    """
    charge_sectors = defaultdict(list)

    for i in range(len(operator)):
        key = operator[i][i]
        charge_sectors[key].append(i)

    return charge_sectors


def project_states(states, operator):
    """
    Projects some given `states` to all the fixed eigenvalues of a given `operator`.

    @param states: List of 2D numpy arrays representing the density matrices of the
        states to be projected.
    @param operator: 2D numpy array representing the matrix form of a non-degenerate
        Hermitian operator which is gonna be used to create the projection.

    @return: A list of 2D numpy arrays representing the projected state density matrices.
    """
    charge_sectors = find_charge_sectors(operator)

    new_states = [np.array([])] * len(states)

    for i, state in enumerate(states):
        new_state = np.zeros_like(state)
        for sector in charge_sectors.values():
            for j in sector:
                for k in sector:
                    new_state[j][k] = state[j][k]

        new_states[i] = new_state

    return new_states


def von_neumann_entropy(state):
    """
    Computes the von Neumann entropy of a given state.

    @param state: 2D numpy array representing the density matrix of a quantum state.

    @return: The von Neumann entropy of the state.
    """
    entropy = -np.trace(state @ logm(state))

    if not np.isclose(np.imag(entropy), 0.0):
        raise ValueError("The von Neumann entropy is supposed to be strictly real.")

    entropy = np.real(entropy)

    return entropy

def numbers_entanglement(states, operator):
    """
    Computes the numbers entanglement of some given `states` over a given `operator`.

    @param states: List of 2D numpy arrays representing the density matrix of a quantum
        state.
    @param operator: 2D numpy array representing an operator in the combined Hilbert
        space. This operator acts only on one of the subsystems.

    @return: A list of each state numbers entanglement for the given operator.
    """
    states_size = len(states)

    states_a = project_states(states, operator)

    number_entanglement_list = [0.0] * states_size
    for i, state, state_a in zip(range(states_size), states, states_a):
        entropy = von_neumann_entropy(state)
        entropy_a = von_neumann_entropy(state_a)

        number_entanglement_list[i] = entropy_a - entropy

    return number_entanglement_list


def numbers_entanglement_distribution(n_states, dim_a, dim_b, qubits=False, add=False):
    """
    Computes a distribution of number entanglements of some given dimensions.

    @param n_states: Number of states to be generated for the computation.
    @param dim_a: Dimension of the first subsystem Hilbert space.
    @param dim_b: Dimension of the second subsystem Hilbert space.
    @param qubits: If True, the number operators used are qubit number operators. If
        False, the number operators used are multilevel number operators.
    @param add: If True, the combined operator is the sum of the two operators acting on
        their respective subsystem. If False, the combined operator is the tensor product
        of the two operators.

    @return: Array containing number entanglements.
    """
    states = [random_separable_state(dim_a, dim_b) for _ in range(n_states)]

    n_operator = qubit_number_operator if qubits else number_operator

    operator, operator_a, _ = separable_operator(n_operator, dim_a, dim_b, add)

    projected_states = project_states(states, operator)
    number_entanglement_list = numbers_entanglement(projected_states, operator_a)

    number_entanglement_array = np.array(number_entanglement_list)

    return number_entanglement_array


def states_asymmetry(n_states, dim, charge_size):
    """
    Computes the asymmetry of a given number of random states with respect to a random
    operator.

    @param n_states: Number of random states to generate.
    @param dim: Dimension of the Hilbert space the states and operator act upon.
    @param charge_size: Size of the charge sectors of the operator.

    @return: A 1D numpy array containing the asymmetry of each state.
    """
    operator = operator_nxn(dim, charge_size)

    states = [random_state(dim) for _ in range(n_states)]

    projected_states = project_states(states, operator)

    asymmetry = np.zeros(n_states)
    for i, state in enumerate(states):
        entropy = von_neumann_entropy(state)
        projected_entropy = von_neumann_entropy(projected_states[i])

        asymmetry[i] = projected_entropy - entropy

    return asymmetry


def histogram_chi(x, dim, suffix=""):
    """
    Draws and saves an histogram plot of `x`, fitted to a chi distribution.

    @param x: Array representing the distribution data points.
    @param dim: Dimension of the combined Hilbert space.
    @param suffix: Suffix to append to the figure name.

    @return: A tuple containing the fitted parameters of the chi distribution.
    """
    plt.figure(figsize=(4, 3), dpi=100)

    bins = len(x) // 100
    count, bins_size, _ = plt.hist(
        x, bins, density=True, color="#1f77b480", label=r"$\Delta S$"
    )

    x_min = bins_size[1]
    x_max = x.max()
    y_min = 0.0
    y_max = 1.05 * np.max(count)

    mean = x.mean()
    median = np.median(x)
    plt.vlines(mean, y_min, y_max, colors="#1f77b4", linestyles="dashed")
    plt.vlines(median, y_min, y_max, colors="#1f77b4", linestyles="dotted")
    k = np.sqrt(dim)
    k, loc, scale = chi.fit(x, k, loc=0.0, scale=5e-3 / dim, method="MLE")

    x = np.linspace(x_min, x_max, 200)
    y = chi.pdf(x, k, loc, scale)
    plt.plot(
        x,
        y,
        color="#ff7f0e",
        label=rf"$\chi(x; k={k:.1f})$",
    )

    mean = chi.mean(k, loc, scale)
    median = chi.median(k, loc, scale)
    plt.vlines(mean, y_min, y_max, colors="#ff7f0e", linestyles="dashed")
    plt.vlines(median, y_min, y_max, colors="#ff7f0e", linestyles="dotted")

    plt.xlabel(r"$\Delta S$")
    plt.ylabel("Count")
    plt.ticklabel_format(axis="x", scilimits=(-1, 4))
    plt.vlines(0.0, 0.0, 0.0, colors="black", linestyles="dashed", label="Mean")
    plt.vlines(0.0, 0.0, 0.0, colors="black", linestyles="dotted", label="Median")

    plt.legend()
    plt.tight_layout()
    plt.savefig(f"hist_chi_D_{dim}" + suffix)

    return k, x.std()


def plot_params(dims, ks, stds, suffix=""):
    """
    Make a plot for each parameter of the chi distribution compared to the system's
    dimensions.

    @param dims: Array of int containing the dimensions of the system.
    @param ks: Array of floats containing the fitted k parameters of the chi
        distribution.
    @param stds: Array of floats containing the standard deviation of the actual distribution.
    @param suffix: Suffix to append to the figure name.
    """
    x_label = r"$d_A d_B$"

    plt.figure(figsize=(4, 3), dpi=100)
    plt.plot(dims, ks)
    plt.xlabel(x_label)
    plt.ylabel(r"k")
    plt.tight_layout()
    plt.savefig("chi_k" + suffix)

    plt.figure(figsize=(4, 3), dpi=100)
    plt.plot(dims, stds)
    plt.xlabel(x_label)
    plt.ylabel(r"$\sigma$")
    plt.tight_layout()
    plt.savefig("chi_std" + suffix)


def histogram(x, dim, suffix=""):
    """
    Draws and saves an histogram plot of `x`.

    @param x: Array representing the distribution data points.
    @param dim: Dimension of the combined Hilbert space.

    @return: A tuple containing the fitted parameters of the chi distribution.
    """
    plt.figure(figsize=(4, 3), dpi=100)

    bins = len(x) // 100
    count, _, _ = plt.hist(x, bins, density=True, color="#1f77b480", label=r"$A(\rho)$")
    y_min = 0.0
    y_max = 1.05 * np.max(count)
    mean = x.mean()

    plt.xlabel(r"$A(\rho)$")
    plt.ylabel("Count")
    plt.ticklabel_format(axis="x", scilimits=(-1, 4))
    plt.vlines(mean, y_min, y_max, colors="black", linestyles="dashed", label="Mean")

    plt.legend()
    plt.tight_layout()
    plt.savefig(f"hist_D_{dim}{suffix}.png")


def plot_mean_std(dims, means, stds, suffix=""):
    """
    Plots the mean and standard deviation of the asymmetry distribution as a function of
    the dimension of the Hilbert space.

    @param dims: List of dimensions of the Hilbert space.
    @param means: List of means of the asymmetry distribution for each dimension.
    @param stds: List of standard deviations of the asymmetry distribution for each
        dimension.
    @param suffix: Suffix to append to the filename of the saved plot.
    """
    plt.figure(figsize=(4, 3), dpi=100)
    plt.plot(dims, means)

    plt.xlabel("Dimension of the Hilbert space")
    plt.ylabel("Mean asymmetry")
    plt.tight_layout()
    plt.savefig(f"mean_asymmetry{suffix}.png")

    plt.figure(figsize=(4, 3), dpi=100)
    plt.plot(dims, stds)

    plt.xlabel("Dimension of the Hilbert space")
    plt.ylabel("Standard deviation of asymmetry")
    plt.tight_layout()
    plt.savefig(f"std_asymmetry{suffix}.png")


if __name__ == "__main__":
    cmd_args = sys.argv

    N_STATES = 10000

    if cmd_args[0] == "asymmetry":
        charge_size = int(cmd_args[1])
        # Parameters
        dims = np.array([10, 100, 200, 300, 400, 500], dtype=np.int64)
        suffix = f"_{charge_size}x{charge_size}"

        means = np.empty_like(dims, dtype=np.float64)
        stds = np.empty_like(dims, dtype=np.float64)

        for i, dim in enumerate(dims):
            print(f"Dim: {dim}")
            distribution = states_asymmetry(N_STATES, dim, charge_size)

            histogram(distribution, dim, suffix)

            means[i] = np.mean(distribution)
            stds[i] = np.std(distribution)

        plot_mean_std(dims, means, stds, suffix)

    elif cmd_args[0] == "number_entanglement":
        qubits = bool(cmd_args[1])
        add = bool(cmd_args[2])

        dims_a = np.array(list(range(1, 4)))
        dims_a = 2**dims_a

        dims = []
        ks = []
        stds = []

        suffix = ""
        if qubits:
            suffix += "_qubits"
        if add:
            suffix += "_add"
        suffix += ".png"

        try:
            for dim_a in dims_a:
                dim_b = dim_a
                dim_total = dim_a * dim_b

                distribution = numbers_entanglement_distribution(
                    N_STATES, dim_a, dim_b, qubits, add
                )

                k, std = histogram_chi(distribution, dim_total, suffix)

                dims.append(dim_total)
                ks.append(k)
                stds.append(std)

        finally:
            dims = np.array(dims)
            ks = np.array(ks)
            stds = np.array(stds)

            plot_params(dims, ks, stds, suffix)

