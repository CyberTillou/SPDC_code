import numpy as np

def CONTRA_SourceARISTIDE():
    """
    Defines the structure of the counter-propagating source with integrated
    microcavity used in Xavier's thesis (88P14).

    Returns
    -------
    h : ndarray
        Layer thicknesses in micrometers (µm).
    xAlu : ndarray
        Aluminum fractions in each Al(x)Ga(1-x)As layer.
    htot : float
        Total thickness in micrometers (µm).
    """

    # Initialize lists for thicknesses and Al fractions
    h = []
    xAlu = []
    htot = 0.0

    # === Bragg mirror at the substrate side (BraggSUB) ===
    for cch in range(36):
        xAlu.extend([90, 35])     # Al composition in %
        h.extend([70.8, 50.1])    # Layer thickness in nm
        htot += 70.8 + 50.1
    cchBragg2 = (cch + 1) * 2 + 1  # Index counter (not used later)

    # === Buffer layer ===
    h.extend([125.1, 129.1])
    xAlu.extend([90, 25])
    htot += 125.1 + 129.1

    # === Quasi-phase-matching region (QPM) ===
    for cch in range(4):
        xAlu.extend([80, 25])
        h.extend([104.3, 129.1])
        htot += 104.3 + 129.1
    cchBragg1 = cchBragg2 + 10  # Index counter (not used later)

    # === Additional buffer layer ===
    xAlu.append(90)
    h.append(125.1)
    htot += 125.1

    # === Bragg mirror at the air side (BraggAIR) ===
    for cch in range(14):
        xAlu.extend([35, 90])
        h.extend([50.1, 70.8])
        htot += 70.8 + 50.1

    # === Cap layer ===
    xAlu.append(0)
    h.append(46.2)
    htot += 50  # MATLAB script added 50 nm instead of 46.2 nm

    # Convert units
    xAlu = np.array(xAlu) * 0.01   # % → fraction
    h = np.array(h) * 0.001        # nm → µm
    htot = htot * 0.001            # nm → µm

    return h, xAlu, htot


# Example usage
if __name__ == "__main__":
    h, xAlu, htot = CONTRA_SourceARISTIDE()
    print("Layer thicknesses (um) =", h)
    print("Aluminum fractions =", xAlu)
    print("Total thickness (um) =", htot)
    print('hello world')
