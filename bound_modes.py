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
        # Loop over each layer (MATLAB order: from substrate to output)
        for i in range(number_of_layers):
            Phi = k * np.sqrt(n[i]**2 - n_eff**2 + 0j) * thicknesses[i]
            gamma_layer = k * np.sqrt(n[i]**2 - n_eff**2 + 0j)

            # MATLAB matrix format (multiplied from right)
            M_layer = np.array([
                [np.cos(Phi), -1j/gamma_layer * np.sin(Phi)],
                [-1j*gamma_layer * np.sin(Phi), np.cos(Phi)]
            ], dtype=complex)

            # MATLAB multiplication order: M = M * M_layer (right multiplication)
            M = M @ M_layer

        gamma_substrate = k * np.sqrt(n_substrate**2 - n_eff**2 + 0j)
        gamma_out = k * np.sqrt(n_out**2 - n_eff**2 + 0j)

        # MATLAB dispersion formula
        dispersion = np.imag(
            gamma_substrate * M[0, 0] + gamma_out * M[1, 1] + 
            M[1, 0] + gamma_substrate * gamma_out * M[0, 1]
        )

    elif polarization.upper() == "TM":
        for i in range(number_of_layers):
            Phi = k * np.sqrt(n[i]**2 - n_eff**2 + 0j) * thicknesses[i]
            gamma_layer = k * np.sqrt(n[i]**2 - n_eff**2 + 0j) / (n[i]**2)

            # MATLAB matrix format (multiplied from right)
            M_layer = np.array([
                [np.cos(Phi), -1j/gamma_layer * np.sin(Phi)],
                [-1j*gamma_layer * np.sin(Phi), np.cos(Phi)]
            ], dtype=complex)

            # MATLAB multiplication order: M = M * M_layer (right multiplication)
            M = M @ M_layer

        gamma_substrate = k * np.sqrt(n_substrate**2 - n_eff**2 + 0j) / (n_substrate**2)
        gamma_out = k * np.sqrt(n_out**2 - n_eff**2 + 0j) / (n_out**2)

        # MATLAB dispersion formula
        dispersion = np.imag(
            gamma_substrate * M[0, 0] + gamma_out * M[1, 1] + 
            M[1, 0] + gamma_substrate * gamma_out * M[0, 1]
        )

    else:
        raise ValueError("Polarization must be either 'TE' or 'TM'.")

    return dispersion


def bound_modes(mode_number, polarization, wavelength, thicknesses, n, n_substrate, n_out, step):
    """
    Finds the effective indices of bound modes in a planar multilayer waveguide
    by searching for sign changes in the dispersion relation.

    Parameters
    ----------
    mode_number : int
        Spatial mode order to compute (1, 2, 3, ...)
    polarization : str
        Polarization, either "TE" or "TM"
    wavelength : float
        Wavelength of the field in vacuum (µm)
    thicknesses : array_like
        Layer thicknesses (µm), excluding the substrate
    n : array_like
        Refractive indices of the layers, excluding the substrate
    n_substrate : float
        Refractive index of the substrate
    n_out : float
        Refractive index of the output medium
    step : float
        Step size for scanning the dispersion curve (typical: 0.01)

    Returns
    -------
    n_eff : list of float
        Effective indices of the guided modes (up to mode_number)
    """

    accuracy = 1e-12
    k = 2 * np.pi / wavelength

    # For guided modes, n_eff should be between max(n_substrate, n_out) and max(n)
    n_min = max(n_substrate, n_out)
    n_max = np.max(n)
    n_eff = []

    # Initialization: sign of dispersion at n_max - step
    initial_sign = np.sign(
        modal_dispersion(n, thicknesses, n_substrate, n_out, polarization, k, n_max - step)
    )

    # Scan from n_max down to n_min
    n_i = n_max - step
    while n_i >= n_min:
        current_sign = np.sign(
            modal_dispersion(n, thicknesses, n_substrate, n_out, polarization, k, n_i)
        )

        # Check for sign change (=> mode found)
        if current_sign != initial_sign:
            # Use bisection method to refine the root
            left = n_i
            right = n_i + step
            while (right - left) > accuracy:
                mid = (left + right) / 2
                mid_sign = np.sign(
                    modal_dispersion(n, thicknesses, n_substrate, n_out, polarization, k, mid)
                )
                if mid_sign == current_sign:
                    left = mid
                else:
                    right = mid
            
            n_eff.append((left + right) / 2)
            initial_sign = current_sign

            if len(n_eff) == mode_number:
                break

        n_i -= step

    return n_eff


if __name__ == "__main__":
    # Parameters
    wavelength = 1.55   # µm
    n_substrate = 1.45  # e.g. SiO2
    n_core = 3.5        # e.g. GaAs
    n_cladding = 1.0    # air
    thicknesses = [0.5]  # µm (core thickness)
    n_layers = [n_core]  # core index

    # Find first TE mode
    modes = bound_modes(
        mode_number=1,
        polarization="TE",
        wavelength=wavelength,
        thicknesses=thicknesses,
        n=n_layers,
        n_substrate=n_substrate,
        n_out=n_cladding,
        step=0.01
    )

    print("Effective index TE0 =", modes)