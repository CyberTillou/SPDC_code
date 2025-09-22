import numpy as np
import torch


def calculate_index(x: float, wavelength: float, temperature: float = 293.15) -> float:
    """ "
    Calculate the refractive index of Al(x)Ga(1-x)As from the aluminum content, the free space
    wavelength and the temperature.

    Based on Afromowitz and Gehrsitz models. Works only above GaAs bandgap.
    Source DOI:
        Afromowitz: https://doi.org/10.1016/0038-1098(74)90014-3
        Gerhsitz: https://doi.org/10.1063/1.373462

    Args:
        x (float): Aluminum concentration.
        wavelength (float): wavelength. Unit: micrometer
        temperature (float): materials temperature. Units: Kelvin

    Return:
        index_real (float): real part of refractive index.
    """
    ### Constants ###
    c = 2.99792e8  # light speed in vacuum (m/s)
    hp = 6.62617e-34  # Planck constant (J*s)
    hbar = hp / (2 * np.pi)  # h bar
    q = 1.60218e-19  # electron charge (C A/s)
    eps0 = 8.85418e-12  # vacuum permittivity (F/m)

    T = temperature

    if x < 0.176 or T == 0:  # use Afromowitz model
        E = 1e6 * (hp * c / q) / wavelength  # conversion micron to eV
        Eoe = 3.65 + 0.871 * x + 0.179 * x**2
        Ed = 36.1 - 2.45 * x
        Eg = 1.424 + 1.266 * x + 0.26 * x**2
        Ef = np.sqrt(2 * Eoe**2 - Eg**2)
        eta = np.pi / 2 * (Ed / (Eoe**3 * (Eoe**2 - Eg**2)))
        H1 = eta / (2 * np.pi) * (Ef**4 - Eg**4)
        H2 = eta / np.pi * (Ef**2 - Eg**2)
        index_real = np.real(
            np.conj(
                np.sqrt(
                    1
                    + H1
                    + H2 * E**2
                    + eta / np.pi * np.log((Ef**2 - E**2) / (Eg**2 - E**2) + 0j) * E**4
                )
            )
        )
    else:  # use Gehrsitz model
        E = 1 / wavelength  # Energie du photon en 1/µm
        E2 = 0.000724  # E2^2(x) (E2(GaAs))^2 @ 185 K
        C2 = 0.00155  # C2 C2(GaAs) @ 185 K
        E3 = 0.001331  # E3^2(x) (E2(AlAs))^2 @ 296.2 K
        C3 = 0.00261  # C3 C2(AlAs) @ 296.2 K
        A = (
            5.9613
            + 7.178 / (10**4) * T
            - 0.953 / (10**6) * T**2
            - 16.159 * x
            + 43.511 * x**2
            - 71.317 * x**3
            + 57.535 * x**4
            - 17.451 * x**5
        )  # A(x)
        C0 = 1 / (
            50.535
            - 150.7 * x
            - 62.209 * x**2
            + 797.16 * x**3
            - 1125 * x**4
            + 503.79 * x**5
        )  # C0(x)
        C1 = (
            21.5647 + 113.74 * x - 122.5 * x**2 + 108.401 * x**3 - 47.318 * x**4
        )  # C1(x)
        E1 = (
            (4.7171 - 3.237 / (10**4) * T - (1.358 / 10**6) * T**2)
            + 11.006 * x
            - 3.08 * x**2
        )  # E1^2(x)
        E0 = (
            (
                1.5192
                + 1.8 * 0.0159 * (1 - 1 / np.tan(15.9 / (2 * 0.0861708 * T)))
                + 1.1 * 0.0336 * (1 - 1 / np.tan(33.6 / (2 * 0.0861708 * T)))
            )
            / 1.239856
            + 1.1308 * x
            + 0.1436 * x**2
        ) ** 2  # E0^2(x)
        R = (1 - x) * C2 / (E2 - E**2) + x * C3 / (E3 - E**2)  # R(x)
        index_real = (A + C0 / (E0 - E**2) + C1 / (E1 - E**2) + R) ** 0.5
    return index_real


def calculate_index_torch(
    x: torch.tensor, wavelength: float, temperature: float = 293.15
) -> torch.tensor:
    """ "
    Calculate the refractive index of Al(x)Ga(1-x)As from the aluminum content, the free space
    wavelength and the temperature. Note: it works only if the input tensor is 0D (only one element)
    or if it a constant tensor with the same value for all elements.

    Based on Afromowitz and Gehrsitz models. Works only above GaAs bandgap.
    Source DOI:
        Afromowitz: https://doi.org/10.1016/0038-1098(74)90014-3
        Gerhsitz: https://doi.org/10.1063/1.373462

    Args:
        x (torch.tensor): Aluminum concentration.
        wavelength (float): wavelength. Unit: micrometer
        temperature (float): materials temperature. Units: Kelvin

    Return:
        index_real (torch.tensor): real part of refractive index.
    """
    ### Constants ###
    c = 2.99792e8  # light speed in vacuum (m/s)
    hp = 6.62617e-34  # Planck constant (J*s)
    hbar = hp / (2 * torch.pi)  # h bar
    q = 1.60218e-19  # electron charge (C A/s)
    eps0 = 8.85418e-12  # vacuum permittivity (F/m)

    T = temperature
    # Need the .any() in case the input tensor is 1D or higher
    if x.any() < 0.176 or T == 0:  # use Afromowitz model
        E = 1e6 * (hp * c / q) / wavelength  # conversion micron to eV
        Eoe = 3.65 + 0.871 * x + 0.179 * x**2
        Ed = 36.1 - 2.45 * x
        Eg = 1.424 + 1.266 * x + 0.26 * x**2
        Ef = torch.sqrt(2 * Eoe**2 - Eg**2)
        eta = torch.pi / 2 * (Ed / (Eoe**3 * (Eoe**2 - Eg**2)))
        H1 = eta / (2 * torch.pi) * (Ef**4 - Eg**4)
        H2 = eta / torch.pi * (Ef**2 - Eg**2)
        index_real = torch.real(
            torch.conj(
                torch.sqrt(
                    1
                    + H1
                    + H2 * E**2
                    + eta
                    / torch.pi
                    * torch.log((Ef**2 - E**2) / (Eg**2 - E**2) + 0j)
                    * E**4
                )
            )
        )
    else:  # use Gehrsitz model
        E = 1 / wavelength  # Energie du photon en 1/µm
        E2 = 0.000724  # E2^2(x) (E2(GaAs))^2 @ 185 K
        C2 = 0.00155  # C2 C2(GaAs) @ 185 K
        E3 = 0.001331  # E3^2(x) (E2(AlAs))^2 @ 296.2 K
        C3 = 0.00261  # C3 C2(AlAs) @ 296.2 K
        A = (
            5.9613
            + 7.178 / (10**4) * T
            - 0.953 / (10**6) * T**2
            - 16.159 * x
            + 43.511 * x**2
            - 71.317 * x**3
            + 57.535 * x**4
            - 17.451 * x**5
        )  # A(x)
        C0 = 1 / (
            50.535
            - 150.7 * x
            - 62.209 * x**2
            + 797.16 * x**3
            - 1125 * x**4
            + 503.79 * x**5
        )  # C0(x)
        C1 = (
            21.5647 + 113.74 * x - 122.5 * x**2 + 108.401 * x**3 - 47.318 * x**4
        )  # C1(x)
        E1 = (
            (4.7171 - 3.237 / (10**4) * T - (1.358 / 10**6) * T**2)
            + 11.006 * x
            - 3.08 * x**2
        )  # E1^2(x)
        E0 = (
            (
                1.5192
                + 1.8 * 0.0159 * (1 - 1 / np.tan(15.9 / (2 * 0.0861708 * T)))
                + 1.1 * 0.0336 * (1 - 1 / np.tan(33.6 / (2 * 0.0861708 * T)))
            )
            / 1.239856
            + 1.1308 * x
            + 0.1436 * x**2
        ) ** 2  # E0^2(x)
        R = (1 - x) * C2 / (E2 - E**2) + x * C3 / (E3 - E**2)  # R(x)
        index_real = (A + C0 / (E0 - E**2) + C1 / (E1 - E**2) + R) ** 0.5
    return index_real