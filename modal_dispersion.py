import numpy as np

def modal_dispersion(n, thicknesses, n_substrate, n_out, polarization, k, n_eff):
    """
    Calculates the modal dispersion relation for a multilayer structure
    using transfer matrix formalism (Chilwell & Hodgkinson, 1984).

    Parameters
    ----------
    n : array_like
        Array of refractive indices of the layers (excluding the substrate).
    thicknesses : array_like
        Array of thicknesses of the layers (µm), corresponding to n.
    n_substrate : float
        Refractive index of the substrate.
    n_out : float
        Refractive index of the output medium (e.g., air).
    polarization : str
        "TE" or "TM".
    k : float
        Vacuum wave-vector (µm⁻¹), k = 2π / λ.
    n_eff : float
        Trial effective index of the guided mode.

    Returns
    -------
    dispersion : float
        Value of the dispersion relation for the given trial effective index.
        A zero crossing corresponds to a guided mode.
    """

    # Start with 2x2 identity transfer matrix
    M = np.eye(2, dtype=complex)
    number_of_layers = len(n)

    if polarization.upper() == "TE":
        # Loop over each layer
        for i in range(number_of_layers):
            Phi = k * np.sqrt(n[i]**2 - n_eff**2) * thicknesses[i]
            gamma_layer = k * np.sqrt(n[i]**2 - n_eff**2)

            # Transfer matrix for this layer
            M_layer = np.array([
                [np.cos(Phi), -(1j/gamma_layer)*np.sin(Phi)],
                [-(1j*gamma_layer)*np.sin(Phi), np.cos(Phi)]
            ], dtype=complex)

            M = M @ M_layer  # Matrix multiplication

        # Boundary conditions for substrate and output medium
        gamma_substrate = k * np.sqrt(n_substrate**2 - n_eff**2)
        gamma_out = k * np.sqrt(n_out**2 - n_eff**2)

        # Dispersion relation
        dispersion = np.imag(
            gamma_substrate*M[0,0] + gamma_out*M[1,1] + M[1,0] + gamma_substrate*gamma_out*M[0,1]
        )

    elif polarization.upper() == "TM":
        # Loop over each layer
        for i in range(number_of_layers):
            Phi = k * np.sqrt(n[i]**2 - n_eff**2) * thicknesses[i]
            gamma_layer = k * np.sqrt(n[i]**2 - n_eff**2) / (n[i]**2)

            # Transfer matrix for this layer
            M_layer = np.array([
                [np.cos(Phi), -(1j/gamma_layer)*np.sin(Phi)],
                [-(1j*gamma_layer)*np.sin(Phi), np.cos(Phi)]
            ], dtype=complex)

            M = M @ M_layer  # Matrix multiplication

        # Boundary conditions for substrate and output medium
        gamma_substrate = k * np.sqrt(n_substrate**2 - n_eff**2) / (n_substrate**2)
        gamma_out = k * np.sqrt(n_out**2 - n_eff**2) / (n_out**2)

        # Dispersion relation
        dispersion = np.imag(
            gamma_substrate*M[0,0] + gamma_out*M[1,1] + M[1,0] + gamma_substrate*gamma_out*M[0,1]
        )

    else:
        raise ValueError("Polarization must be either 'TE' or 'TM'.")

    return dispersion
