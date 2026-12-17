# coding=utf-8

"""
@author: Nicolas Levasseur

File calculating the mean number entanglement according to the dimension of the total
Hilbert space. The system is bipartite, and so the number entanglement is calculated
accross a wide range of separable density matrices.
"""

from collections import defaultdict

import numpy as np

import matplotlib.pyplot as plt

from scipy.linalg import logm
from scipy.stats import chi

SQRT_2_OVER_2 = np.sqrt(2.0) / 2.0


rng = np.random.default_rng()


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
    # Parameters
    N_STATES = 10000
    dims = np.array([10, 100, 200, 300, 400, 500], dtype=np.int64)
    charge_size = 2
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
