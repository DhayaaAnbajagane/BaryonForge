from copy import deepcopy
import numpy as np
import pyccl as ccl
import warnings

from scipy import interpolate, special, integrate
from ..utils import safe_Pchip_minimize
from .misc import Truncation, WrappedProfile
from . import Schneider19 as S19, Base
from .Thermodynamic import (G, Msun_to_Kg, Mpc_to_m, kb_cgs, m_p, m_to_cm)

__all__ = ['model_params', 'AricoProfiles', 
           'DarkMatter', 'TwoHalo', 'Stars', 'Gas', 'BoundGas', 'EjectedGas', 'ReaccretedGas', 'CollisionlessMatter',
           'DarkMatterOnly', 'DarkMatterBaryon', 'Pressure', 'NonThermalFrac', 'Temperature']


model_params = ['cdelta', 'a', 'n', #DM profle params and relaxation params
                'q', 'p', #Two Halo
                'cutoff', 'proj_cutoff', #Cutoff parameters (numerical)
                
                'theta_out', 'theta_inn', 'M_inn', 'M_c', 'mu', 'beta', 
                'M_r', 'beta_r', 'eta', 'theta_rg', 'sigma_rg', 'epsilon_hydro', #Default gas profile param

                'M1_0', 'alpha_g', 'epsilon_h', #Star params
                'M1_fsat', 'eps_fsat', 'alpha_fsat', 'delta_fsat', 'gamma_fsat', #Satellite galaxy params

                'A_nt', 'alpha_nt', #Pressure params
                'mean_molecular_weight', #Gas number density params
               ]


class AricoProfiles(Base.BaseBFGProfiles):
    __doc__ = (S19.SchneiderProfiles.__doc__.replace('Schneider', 'Arico')
               + '\n\nAricoProfiles defaults `r_max_int` to 10 comoving Mpc; pass an explicit value to override.')

    #Define the new param names
    model_param_names = model_params
    hyper_param_names = Base.hyper_params

    #Use a smaller r_max, since most profiles are truncated at R200c now.
    def __init__(self, r_max_int = 10, **kwargs):

        #Call the base class explicitly (not super()) so that classes which also inherit
        #from Schneider19 classes (eg. DarkMatterOnlywithLSS) do not run their __init__.
        Base.BaseBFGProfiles.__init__(self, **kwargs, r_max_int = r_max_int)
                
    
    def _get_gas_params(self, M, a, cosmo):
        """
        Compute gas parameters based on halo mass and redshift.

        This method calculates key gas parameters, including the slope (\( \\beta \)) and the 
        inner and outer radius ratios (\( \\theta_{\\text{inn}} \) and \( \\theta_{\\text{out}} \)), 
        which are used to model the gas profile in halos.

        Parameters
        ----------
        M : array_like
            Halo masses, in units of solar masses.
        a : float
            Scale factor, related to redshift by ``z = 1/a - 1``.
        cosmo : object
            Cosmology wrapper. Accepted for interface consistency; this
            parameterization does not use it.

        Returns
        -------
        beta : array_like
            The slope parameter for each halo mass, defined as:

            .. math::

                \\beta = 3 - \\left(\\frac{M_{\\text{inn}}}{M}\\right)^{\mu}

            where \( M_{\\text{inn}} \) and \( \mu \) are model parameters.
        theta_out : array_like
            The outer temperature ratio, set to a constant value for all masses.
        theta_inn : array_like
            The inner temperature ratio, set to a constant value for all masses.
        """
        
        beta = 3 - np.power(self.M_inn/M, self.mu) * np.ones_like(M)
        beta = np.clip(beta, -1, None)
        
        #Use M_c as the mass-normalization for simplicity sake
        theta_out = self.theta_out * np.ones_like(M) 
        theta_inn = self.theta_inn * np.ones_like(M)
        
        beta     = beta[:, None]
        theta_out = theta_out[:, None]
        theta_inn = theta_inn[:, None]
        
        return beta, theta_out, theta_inn
    

    def _get_star_frac(self, M, a, cosmo, satellite = False):
        r"""
        Compute the stellar fraction as a function of halo mass and redshift.

        This method calculates the stellar fraction, \( f_{\text{CG}} \), using a parametric model 
        based on fitting functions from Behroozi et al. (2013) and param values from Kravtsov et al. (2018). 
        The model accounts for redshift evolution and includes an optional modification for satellite galaxies.

        Parameters
        ----------
        M : array_like
            Halo masses, in units of solar masses.
        a : float
            Scale factor, related to redshift by ``z = 1/a - 1``.
        cosmo : object
            Cosmology wrapper providing the cosmic baryon fraction.
        satellite : bool, optional
            If True, modifies the stellar fraction parameters for satellite galaxies. 
            Default is False.

        Returns
        -------
        fCG : array_like
            The computed stellar fraction for each input halo mass and redshift.

        Notes
        -----
        - The model parameters are derived from the fitting functions in Behroozi et al. (2013) 
        and include terms for redshift evolution and halo mass dependence.
        - For satellite galaxies, all parameters are adjusted using a scaling factor, `alpha_sat`.
        - The stellar fraction is computed as:

        .. math::

            f_{\text{CG}} = \epsilon \cdot \frac{M_1}{M} 
            \cdot 10^{g(x) - g(0)}

        where:
        - \( x = \log_{10}(M / M_1) \)
        - \( g(x) \) is a complex function of \( x \), \(\alpha\), \(\delta\), and \(\gamma\).
        - \(\epsilon\), \(M_1\), \(\alpha\), \(\delta\), and \(\gamma\) are redshift-dependent parameters.
        """

        #Based on fitting function of Behroozi+2013 and data from Kravtsov+2018
        #see Eq A16-17 in https://arxiv.org/pdf/1911.08471
        M1_a    = -1.793
        M1_z    = -0.251
        eps_0   = np.log10(0.023)
        eps_a   = -0.006
        eps_a2  = -0.119
        alpha_0 = -1.779
        alpha_a = 0.731
        delta_0 = 4.394
        delta_a = 2.608
        delta_z = -0.043
        gamma_0 = 0.547
        gamma_a = 1.319
        gamma_z = 0.279

        z   = 1/a - 1
        nu  = np.exp(-4*a**2)
        M1  = self.M1_0 * np.power(10, (M1_a*(a - 1) + M1_z * z)*nu)
        eps = np.power(10, eps_0 + nu*(eps_a*(a - 1)) + eps_a2 * (a - 1))
        alpha = alpha_0 + nu*(alpha_a*(a - 1))
        delta = delta_0 + nu*(delta_a*(a - 1) + delta_z*z)
        gamma = gamma_0 + nu*(gamma_a*(a - 1) + gamma_z*z)

        x   = np.log10(M/M1)
        g_x = -np.log10(np.power(10, alpha * x) + 1) + delta * np.power(np.log10(1 + np.exp(x)), gamma)/(1 + np.exp(np.clip(10**-x, None, 30)))
        g_0 = -np.log10(np.power(10, alpha * 0) + 1) + delta * np.power(np.log10(1 + np.exp(0)), gamma)/(1 + np.exp(10**-0))
        fCG = eps * (M1/M) * np.power(10, g_x - g_0)
        
        
        #Now compute the satellite galaxy fraction
        M1    *= self.M1_fsat
        eps   *= self.eps_fsat
        alpha *= self.alpha_fsat
        delta *= self.delta_fsat
        gamma *= self.gamma_fsat
        
        x   = np.log10(M/M1)
        g_x = -np.log10(np.power(10, alpha * x) + 1) + delta * np.power(np.log10(1 + np.exp(x)), gamma)/(1 + np.exp(np.clip(10**-x, None, 30)))
        g_0 = -np.log10(np.power(10, alpha * 0) + 1) + delta * np.power(np.log10(1 + np.exp(0)), gamma)/(1 + np.exp(10**-0))
        fSG = eps * (M1/M) * np.power(10, g_x - g_0)
        
        
        #Some simple consistency relations that must be obeyed
        #f_CG <= f_bar. We enforce this by clipping.
        #f_star <= f_bar. We enforced this by reducing fSG accordingly
        f_bar = cosmo.cosmo.params.Omega_b/cosmo.cosmo.params.Omega_m
        fCG   = np.clip(fCG, 1e-10, f_bar) #Need small value, not literally 0 to avoid log10(0) errors.
        f_str = fCG + fSG
        fSG   = fSG - np.clip(f_str - f_bar, 0, None)
        fSG   = np.clip(fSG, 0, None) #This can be literally 0 since there is no log10 step

        return fSG if satellite else fCG
    
    
    def get_f_star(self, M_use, a, cosmo):
        return self.get_f_star_cen(M_use, a, cosmo) + self.get_f_star_sat(M_use, a, cosmo)
    
    def get_f_star_cen(self, M_use, a, cosmo):
        return self._get_star_frac(M_use, a, cosmo, satellite = False)
    
    def get_f_star_sat(self, M_use, a, cosmo):
        return self._get_star_frac(M_use, a, cosmo, satellite = True)
    

    def _get_gas_frac(self, M, a, cosmo):
        """
        Compute the bound, reaccreted and ejected gas fractions as a function of halo mass.

        Parameters
        ----------
        M : array_like
            Halo masses, in units of solar masses.
        a : float
            Scale factor.
        cosmo : ccl.Cosmology
            Cosmology, used for the cosmic baryon fraction.

        Returns
        -------
        f_bg, f_rg, f_eg : array_like
            The bound, reaccreted and ejected gas fractions.

        Notes
        -----
        With the gas fraction :math:`f_{\\rm gas} = f_{\\rm bar} - f_\\star`, the halo gas is
        :math:`f_{\\rm hg} = f_{\\rm gas} / (1 + (M_c/M)^\\beta)` and the ejected gas is
        :math:`f_{\\rm eg} = f_{\\rm gas} - f_{\\rm hg}`. The reaccreted gas is
        :math:`f_{\\rm rg} = f_{\\rm eg} / (1 + (M_r/M)^{\\beta_r})`, capped at :math:`f_{\\rm hg}`,
        and the bound gas is :math:`f_{\\rm bg} = f_{\\rm hg} - f_{\\rm rg}`.
        """

        f_cg  = self.get_f_star_cen(M, a, cosmo)
        f_sg  = self.get_f_star_sat(M, a, cosmo)
        f_str = f_cg + f_sg
        f_bar = cosmo.cosmo.params.Omega_b/cosmo.cosmo.params.Omega_m
        
        f_gas = np.clip(f_bar - f_str, 1e-10, None) #Total gas fraction should be non-zero to avoid log10 errors
        
        f_hg  = f_gas / (1 + np.power(self.M_c/M, self.beta))
        f_eg  = f_gas - f_hg #By definition f_hg <= f_gas
        f_rg  = (f_gas - f_hg) / (1 + np.power(self.M_r/M, self.beta_r))
        f_rg  = np.clip(f_rg, None, f_hg) #Reaccreted gas cannot be more than halo gas 
        f_bg  = f_hg - f_rg
        
        return f_bg, f_rg, f_eg
    

    def get_f_gas(self, M, a, cosmo):
        f = self._get_gas_frac(M, a, cosmo)
        return f[0] + f[1] + f[2]


class DarkMatter(AricoProfiles):
    """
    Class for modeling the dark matter density profile using the NFW (Navarro-Frenk-White) framework.

    This class extends `AricoProfiles` to compute the dark matter density profile, incorporating 
    flexible concentration-mass relations and a truncated profile at large radii. 

    Notes
    -----
    The dark matter profile is calculated using the NFW formula, which depends on the halo's 
    mass and concentration. The normalization is determined analytically to ensure that the 
    total mass within the virial radius matches the input halo mass.

    The density profile is given by:

    .. math::

        \\rho(r) = 
        \\begin{cases} 
        \\frac{\\rho_c}{(r/r_s)(1 + r/r_s)^2}, & r \\leq R \\\\ 
        0, & r > R
        \\end{cases}

    where:
    - \( \\rho_c \) is the characteristic density, computed using the halo mass.
    - \( r_s \) is the scale radius, defined as \( R/c \), where \( R \) is the virial radius and \( c \) 
    is the concentration parameter.
    """

    def _real(self, cosmo, r, M, a):

        r_use = np.atleast_1d(r)
        M_use = np.atleast_1d(M)

        c_M_relation = self._get_c_M_relation() #Diemer15 unless c_M_relation or cdelta is given
            
        c   = c_M_relation(cosmo, M_use, a)
        c   = np.where(np.isfinite(c), c, 1) #Set default to r_s = R200c if c200c broken (normally for low mass obj in some cosmologies)
        R   = self.mass_def.get_radius(cosmo, M_use, a)/a #in comoving Mpc
        r_s = R/c

        #Get the normalization (rho_c) analytically since we don't have a truncation radii like S19 does
        Norm  = 4*np.pi*r_s**3 * (np.log(1 + c) - c/(1 + c))
        rho_c = M_use/Norm

        r_s, c, rho_c = r_s[:, None], c[:, None], rho_c[:, None]
        r_use, R      = r_use[None, :], R[:, None]


        kfac = self._soft_cutoff(r_use) #Extra exponential cutoff
        prof = rho_c/(r_use/r_s * (1 + r_use/r_s)**2) * kfac
        prof = np.where(r_use <= R, prof, 0)
        
        #Handle dimensions so input dimensions are mirrored in the output
        if np.ndim(r) == 0: prof = np.squeeze(prof, axis=-1)
        if np.ndim(M) == 0: prof = np.squeeze(prof, axis=0)

        return prof


class TwoHalo(AricoProfiles, S19.TwoHalo):
    __doc__ = S19.TwoHalo.__doc__.replace('SchneiderProfiles', 'AricoProfiles')


class Stars(AricoProfiles):
    """
    Class for modeling the stellar density profile in halos.

    This class extends `AricoProfiles` to compute the density profile of stars within halos. 
    The profile accounts for the stellar fraction, redshift evolution, and a normalized 
    radial distribution.

    Parameters
    ----------
    r_min_int : float, optional
        Lower radius for the stellar-mass normalization, in comoving Mpc. Default is ``1e-6``.
    r_max_int : float, optional
        Upper radius for the stellar-mass normalization, in comoving Mpc. Default is 5.
    **kwargs
        Shared Arico20 model parameters and base-profile options.

    Notes
    -----
    - The radial profile is modeled with a power-law dependence and an exponential cutoff, 
      normalized to integrate to the stellar mass within the halo.
    - The stellar fraction is computed using the `_get_star_frac` method, which depends on 
      halo mass and redshift.
    
    The stellar density profile is given by:

    .. math::

        \\rho_{\\star}(r) = \\frac{f_{\\text{cga}} M}{R_h r^{\\alpha_g}} 
        \\cdot \\exp\\left(-\\frac{r^2}{4 R_h^2}\\right) 
        \\cdot \\frac{1}{N}

    where:
    - \( f_{\\text{cga}} \) is the stellar fraction at a given halo mass and redshift.
    - \( M \) is the halo mass.
    - \( R_h \) is the scale radius, proportional to the halo virial radius.
    - \( \\alpha_g \) is the power-law slope parameter.
    - \( N \) is the numerically computed normalization factor, computed to ensure mass conservation.
    """

    def __init__(self, r_min_int = 1e-6, r_max_int = 5, **kwargs):
        
        super().__init__(r_min_int = r_min_int, r_max_int = r_max_int, **kwargs)
        
        #For some reason, we need to make this extreme in order
        #to prevent ringing in the profiles. Haven't figured out
        #why this is the case. We also change the plaw to be close to -3.
        #If exactly -3 we get CCL spline error, and being close to -3 results in
        #convergent predictions for alpha_g >> 2
        self.update_precision_fftlog(padding_lo_fftlog = 1e-5, padding_hi_fftlog = 1e5)
        self.update_precision_fftlog(plaw_fourier = -3 + 1e-4)

    
    def _real(self, cosmo, r, M, a):

        r_use = np.atleast_1d(r)
        M_use = np.atleast_1d(M)

        R     = self.mass_def.get_radius(cosmo, M_use, a)/a #in comoving Mpc

        f_cga = self.get_f_star_cen(M_use, a, cosmo)[:, None]
        R_h   = self.epsilon_h * R[:, None]

        #Integrate over wider region in radii to get normalization of star profile
        #There's no way the profile has any support than 5Mpc. So use a narrower range.
        r_integral    = np.geomspace(self.r_min_int, self.r_max_int, self.r_steps)
        prof_integral = 1 / R_h / np.power(r_integral, self.alpha_g) * np.exp(-np.power(r_integral/2/R_h, 2))
        Normalization = integrate.trapezoid(4 * np.pi * r_integral**2 * prof_integral, r_integral, axis = -1)[:, None]
        
        #Final profile. No truncation needed since exponential cutoff already does that for us
        prof = f_cga*M_use[:, None] / R_h / np.power(r_use, self.alpha_g) * np.exp(-np.power(r_use/2/R_h, 2)) / Normalization

        #Handle dimensions so input dimensions are mirrored in the output
        if np.ndim(r) == 0: prof = np.squeeze(prof, axis=-1)
        if np.ndim(M) == 0: prof = np.squeeze(prof, axis=0)

        return prof


class BoundGasUntruncated(AricoProfiles):
    """
    Computes the bound gas density profile in halos.

    This class extends `AricoProfiles` to model the density profile of bound gas in halos,
    following the updated model from [Arico et al. (2020)](https://arxiv.org/pdf/2009.14225).
    Unlike previous models, this profile is not truncated at the halo boundary, making it
    suitable for extended temperature and pressure calculations.

    Parameters
    ----------
    None
        This class inherits all parameters from `AricoProfiles`.

    Notes
    -----
    - The radial profile is governed by two characteristic radii:
        1. \( R_{\\text{co}} \): Core radius, controlling the inner density profile.
        2. \( R_{\\text{ej}} \): Outer radius, regulating the decline at large scales.
    - The bound gas fraction (\( f_{\\text{bg}} \)) is obtained by subtracting the stellar 
      and ejected gas fractions from the total baryon fraction.
    - The density profile is defined as:

      .. math::

          \\rho_{\\text{bg}}(r) = \\frac{f_{\\text{bg}} M}{N} 
          \\cdot \\frac{1}{(1 + u)^{\\beta}} 
          \\cdot \\frac{1}{(1 + v^2)^2}

      where:
      - \( u = r / R_{\\text{co}} \), \( v = r / R_{\\text{ej}} \)
      - \( R_{\\text{co}} = \\theta_{\\text{inn}} R \), \( R_{\\text{ej}} = \\theta_{\\text{out}} R \)
      - \( \\beta \) is a slope parameter, and \( N \) is a normalization factor.
      - \( R \) represents the halo radius defined by a spherical overdensity criterion.

    This model naturally transitions to an NFW profile at large scales, ensuring consistency
    with standard halo models. The implementation includes an adaptive radial integration
    to account for sharp transitions at the halo boundary. Its cored inner branch is finite
    at ``r = 0``.
    """

    def _real(self, cosmo, r, M, a):


        r_use = np.atleast_1d(r)
        M_use = np.atleast_1d(M)

        R = self.mass_def.get_radius(cosmo, M_use, a)/a #in comoving Mpc

        f_bg = self._get_gas_frac(M_use, a, cosmo)[0][:, None]

        #Get gas params
        beta, theta_out, theta_inn = self._get_gas_params(M_use, a, cosmo)
        R_co = theta_inn*R[:, None]
        R_ej = theta_out*R[:, None]
        
        u = r_use/R_co
        v = r_use/R_ej

        #Now compute the large-scale behavior (which is an NFW profile)
        c_M_relation = self._get_c_M_relation() #Diemer15 unless c_M_relation or cdelta is given
            
        c     = c_M_relation(cosmo, M_use, a)
        c     = np.where(np.isfinite(c), c, 1) #Set default to r_s = R200c if c200c broken (normally for low mass obj in some cosmologies)
        r_s   = (R/c)[:, None]
        x     = r_use / r_s
        y1    = np.power(1 + R_ej/R_co, -beta)/4 * (R_ej/r_s) * np.power(1 + R_ej/r_s, 2)
        
        #Do normalization halo-by-halo, since we want custom radial ranges.
        #This way, we can handle sharp transition at R200c without needing
        #super fine resolution in the grid.
        Normalization = np.ones(M_use.shape) #Float array, even if M is an integer
        for m_i in range(M_use.shape[0]):
            r_integral = np.geomspace(self.r_min_int, R[m_i], self.r_steps)
            u_integral = r_integral/R_co[m_i]
            v_integral = r_integral/R_ej[m_i]        

            prof_integral = 1/(1 + u_integral)**beta[m_i] / (1 + v_integral**2)**2
            prof_integral = np.where(r_integral <= R[m_i], prof_integral, 0)
            Normalization[m_i] = integrate.trapezoid(4 * np.pi * r_integral**2 * prof_integral, r_integral)

        Normalization = Normalization[:, None]

        del u_integral, v_integral, prof_integral

        prof  = 1/(1 + u)**beta / (1 + v**2)**2
        # This outer branch is not selected at the origin, where the inner
        # core is finite. Keep its unused denominator finite as well.
        x_outer = np.where(x == 0, 1.0, x)
        nfw   = y1 / x_outer / np.power(1 + x_outer, 2)
        prof  = np.where(v <= 1, prof, nfw) 
        prof *= f_bg*M_use[:, None] / Normalization #This profile is allowed to go beyond R200c!
        
        kfac = self._soft_cutoff(r_use[None, :]) #Extra exponential cutoff
        prof  = prof * kfac
        
        #Handle dimensions so input dimensions are mirrored in the output
        if np.ndim(r) == 0: prof = np.squeeze(prof, axis=-1)
        if np.ndim(M) == 0: prof = np.squeeze(prof, axis=0)

        return prof
    

class BoundGas(BoundGasUntruncated):
    """
    Class for modeling the bound gas density profile in halos. Simply the `BoundGasUntruncated`
    class but truncated at the radius set by `mass_def` (default `MassDef200c`).

    This class extends `AricoProfiles` to compute the density profile of bound gas within halos.
    This follows the updated model from https://arxiv.org/pdf/2009.14225 rather than the original
    model.

    Notes
    -----
    - Radial dependence is modeled using two scale radii:
        1. \( R_{\\text{co}} \): Core radius, controlling the central density slope.
        2. \( R_{\\text{ej}} \): Outer radius, controlling the cutoff.
    - The bound gas fraction (\( f_{\\text{bg}} \)) is derived by subtracting the contributions of 
      stellar and ejected gas fractions from the total baryon fraction.

    The density profile is given by:

    .. math::

        \\rho_{\\text{bg}}(r) = 
        \\begin{cases} 
        \\frac{f_{\\text{bg}} M}{N} 
        \\cdot \\frac{1}{(1 + u)^{\\beta}} 
        \\cdot \\frac{1}{(1 + v^2)^2}, & r \\leq R \\\\ 
        0, & r > R
        \\end{cases}


    where:
    - \( u = r / R_{\\text{co}} \), \( v = r / R_{\\text{ej}} \)
    - \( R_{\\text{co}} = \\theta_{\\text{inn}} R \), \( R_{\\text{ej}} = \\theta_{\\text{out}} R \)
    - \( \\beta \) is the slope parameter, and \( N \) is the normalization factor.
    - R is the spherical overdensity radius of the halo
    """

    def _real(self, cosmo, R, M, a):
        return super()._real(cosmo, R, M, a) * Truncation(epsilon_trunc = 1, mass_def = self.mass_def)._real(cosmo, R, M, a)
        


class EjectedGas(AricoProfiles):
    """
    Class for modeling the ejected gas density profile in halos.

    This class extends `AricoProfiles` to compute the density profile of gas that has been 
    ejected from halos due to feedback processes, such as supernovae or AGN activity. 
    The profile is a simple Gaussian, with a scale set by the escape radius.

    Notes
    -----
    - The ejected gas fraction (\( f_{\\text{eg}} \)) is calculated as the remainder of the 
      baryonic fraction after subtracting the stellar and bound gas components.
    - The ejection radius (\( R_{\\text{ej}} \)) is derived from the escape radius, scaled 
      by a parameter \( \eta \).
    - The radial density profile follows a Gaussian distribution, normalized to integrate 
      to the total ejected gas mass.

    The density profile is given by:

    .. math::

        \\rho_{\\text{eg}}(r) = \\frac{f_{\\text{eg}} M}{(2 \\pi R_{\\text{ej}}^2)^{3/2}} 
        \\cdot \\exp\\left(-\\frac{r^2}{2 R_{\\text{ej}}^2}\\right)

    where:
    - \( f_{\\text{eg}} \) is the ejected gas fraction.
    - \( M \) is the halo mass.
    - \( R_{\\text{ej}} = \\eta \\cdot R_{\\text{esc}} \), where \( R_{\\text{esc}} \) is 
      the escape radius calculated from the halo's escape velocity.
    """

    def _real(self, cosmo, r, M, a):


        r_use = np.atleast_1d(r)
        M_use = np.atleast_1d(M)

        R = self.mass_def.get_radius(cosmo, M_use, a)/a #in comoving Mpc

        f_eg = self._get_gas_frac(M_use, a, cosmo)[2][:, None]

        #Now use the escape radius, which is r_esc = v_esc * t_hubble
        #and this reduces down to just 1/2 * sqrt(Delta) * R_Delta
        assert self.mass_def.name[-1] == 'c', f"Escape radius cannot be calculated for mass_def = {self.mass_def.name}. Use critical overdensity."
        R_esc = 1/2 * np.sqrt(self.mass_def.Delta) * R
        R_ej  = self.eta * 0.75 * R_esc
        R_ej  = R_ej[:, None]

        kfac = self._soft_cutoff(r_use[None, :]) #Extra exponential cutoff
        prof  = f_eg * M_use[:, None] / np.power(2*np.pi*R_ej**2, 3/2) * np.exp(-np.power(r_use/R_ej, 2)/2) * kfac

        #Handle dimensions so input dimensions are mirrored in the output
        if np.ndim(r) == 0: prof = np.squeeze(prof, axis=-1)
        if np.ndim(M) == 0: prof = np.squeeze(prof, axis=0)

        return prof



class ReaccretedGas(AricoProfiles):
    """
    Class for modeling the reaccreted gas density profile in halos.

    This class extends `AricoProfiles` to compute the density profile of gas that has been 
    reaccreted onto halos after being ejected, incorporating redshift evolution and mass dependence.

    Notes
    -----
    - The reaccreted gas fraction (\( f_{\\text{rg}} \)) is derived by subtracting the contributions 
      of stellar, ejected, and bound gas fractions from the total baryon fraction.
    - The radial profile is modeled as a Gaussian distribution with a peak radius (\( R_{\\text{rg}} \)) 
      and width (\( \sigma_{\\text{rg}} \)).
    - The profile is normalized analytically to ensure that the total reaccreted gas mass integrates correctly.

    The density profile is given by:

    .. math::

        \\rho_{\\text{rg}}(r) = \\frac{f_{\\text{rg}} M}{N} 
        \\cdot \\frac{1}{\\sqrt{2 \\pi \\sigma_{\\text{rg}}^2}} 
        \\cdot \\exp\\left(-\\frac{(r - R_{\\text{rg}})^2}{2 \\sigma_{\\text{rg}}^2}\\right)

    where:
    - \( f_{\\text{rg}} \) is the reaccreted gas fraction.
    - \( M \) is the halo mass.
    - \( R_{\\text{rg}} = \\theta_{\\text{rg}} R \) is the characteristic radius for reaccreted gas.
    - \( \sigma_{\\text{rg}} = \\sigma_{\\text{rg}} R \) is the standard deviation of the Gaussian profile.
    - \( N \) is the normalization factor, computed analytically to ensure mass conservation.
    """

    def _real(self, cosmo, r, M, a):


        r_use = np.atleast_1d(r)
        M_use = np.atleast_1d(M)

        R = self.mass_def.get_radius(cosmo, M_use, a)/a #in comoving Mpc

        f_rg = self._get_gas_frac(M_use, a, cosmo)[1][:, None]
        
        #Get gas params
        R_rg = self.theta_rg*R[:, None]
        S_rg = self.sigma_rg*R[:, None]
        R    = R[:, None]
        
        #Can get normalization analytically
        t1   =  2 * np.sqrt(2 * np.pi) * (np.exp(-R_rg**2 / (2 * S_rg**2)) * R_rg - np.exp(-(R_rg - R)**2 / (2 * S_rg**2)) * (R_rg + R))
        t2   =  2 * np.pi * (R_rg**2 + S_rg**2) * special.erf(R_rg / (np.sqrt(2) * S_rg))
        t3   = -2 * np.pi * (R_rg**2 + S_rg**2) * special.erf((R_rg - R) / (np.sqrt(2) * S_rg))
        Norm = t1 * S_rg + t2 + t3

        prof  = 1/np.sqrt(2*np.pi*S_rg**2) * np.exp(-np.power((r_use - R_rg)/S_rg, 2)/2)
        prof *= f_rg*M_use[:, None]/Norm
        prof  = np.where(r_use[None, :] <= R, prof, 0)

        #Handle dimensions so input dimensions are mirrored in the output
        if np.ndim(r) == 0: prof = np.squeeze(prof, axis=-1)
        if np.ndim(M) == 0: prof = np.squeeze(prof, axis=0)


        return prof
    

class Gas(WrappedProfile, AricoProfiles):
    """
    Convenience class for combining gas components in halos.

    The `Gas` class provides a unified interface for modeling the total gas profile in halos. 
    It combines contributions from the following components:
    - `BoundGas`: Represents the bound gas component within halos.
    - `EjectedGas`: Represents gas that has been ejected from halos due to feedback processes.
    - `ReaccretedGas`: Represents gas that has been reaccreted onto halos after ejection.

    This class simplifies calculations by leveraging the logic and methods of these individual 
    gas components and combining their profiles into a single representation.
    """

    def __init__(self, **kwargs): self.myprof = BoundGas(**kwargs) + EjectedGas(**kwargs) + ReaccretedGas(**kwargs)


class ModifiedDarkMatter(AricoProfiles):
    r"""
    Class for modeling the modified dark matter density profile in halos.

    This class extends `AricoProfiles` to compute a dark matter profile modified by baryonic effects, 
    such as the influence of gas on the gravitational potential. It uses both 
    a gravity-only dark matter profile (`DarkMatter`) and a bound gas profile (`BoundGas`) to 
    account for the redistribution of dark matter mass within halos.

    Parameters
    ----------
    gas : BoundGas, optional
        Instance of the `BoundGas` class representing the bound gas component. 
        If not provided, a default `BoundGas` object is created.
    gravityonly : DarkMatter, optional
        Instance of the `DarkMatter` class representing the gravity-only dark matter component.
        If not provided, a default `DarkMatter` object is created.
    **kwargs
        Additional arguments passed to initialize the parent `AricoProfiles` class and associated components.

    Notes
    -----
    - The modified profile accounts for the interplay between gas and dark matter through 
      a redistribution of mass, ensuring physical consistency.
    - A minimization routine is used to solve a key equation for the 
      characteristic radius \( r_p \).
    - The final profile is normalized using the characteristic density (\( \rho_c \)) derived 
      from analytical relations.

    The modified dark matter density profile is given by:

    .. math::

        \rho_{\text{DM}}(r) = 
        \begin{cases} 
        \frac{\rho_c}{(r/r_s)(1 + r/r_s)^2}, & r < r_p \\ 
        p_{\text{Gro}} - p_{\text{BG}}, & r \geq r_p, r \leq R \\ 
        0, & r > R
        \end{cases}

    where:
    - \( \rho_c \) is the characteristic density derived from the gravitational and gas components.
    - \( r_s = R / c \) is the scale radius.
    - \( r_p \) is the radius obtained by solving the balance equation for dark matter and gas.
    - \( p_{\text{Gro}} \) and \( p_{\text{BG}} \) are the gravity-only dark-matter and bound-gas densities, respectively, evaluated just inside the halo radius.
    """

    def __init__(self, gas = None, gravityonly = None, **kwargs):
        
        self.Gas   = gas
        self.GravityOnly = gravityonly
        
        if self.Gas is None: self.Gas = BoundGas(**kwargs) 
        if self.GravityOnly is None: self.GravityOnly = DarkMatter(**kwargs)

        super().__init__(**kwargs)
    
    def _real(self, cosmo, r, M, a):

        r_use = np.atleast_1d(r)
        M_use = np.atleast_1d(M)

        c_M_relation = self._get_c_M_relation() #Diemer15 unless c_M_relation or cdelta is given
            
        c   = c_M_relation(cosmo, M_use, a)
        c   = np.where(np.isfinite(c), c, 1) #Set default to r_s = R200c if c200c broken (normally for low mass obj in some cosmologies)
        R   = self.mass_def.get_radius(cosmo, M_use, a)/a #in comoving Mpc
        r_s = R/c        
        r_s = r_s[:, None]
        fDM = 1 - cosmo.cosmo.params.Omega_b/cosmo.cosmo.params.Omega_m

        #Solving equation A10 of https://arxiv.org/pdf/1911.08471 through minimization
        #The densities at R are evaluated just inside R, since the truncated profiles
        #(eg. BoundGas) are exactly zero at r = R and beyond.
        rp    = np.geomspace(self.r_min_int, self.r_max_int, self.r_steps)
        R_in  = R * (1 - 1e-6)
        pGro  = np.array([self.GravityOnly.real(cosmo, r, m, a) for r, m in zip(R_in, M_use)])[:, None]
        pBG   = np.array([self.Gas.real(cosmo, r, m, a) for r, m in zip(R_in, M_use)])[:, None]
        LHS   = rp * np.power(rp + r_s, 2) * (pGro - pBG) * (np.log(1 + rp/r_s) - 1/(1 + r_s/rp)) + (pGro - pBG)/3 * (R[:, None]**3 - rp**3)
        RHS   = fDM * M_use[:, None] / (4*np.pi)
        rp    = np.exp([safe_Pchip_minimize((LHS - RHS)[m_i], np.log(rp)) for m_i in range(LHS.shape[0])])[:, None]
        
        #Get the normalization based on equation A8 of https://arxiv.org/pdf/1911.08471
        rho_c = (pGro - pBG) * (rp/r_s) * np.power(1 + rp/r_s, 2)

        #Now the final profile
        prof  = rho_c / (r_use/r_s) / np.power(1 + r_use/r_s, 2)
        prof  = np.where(r_use[None, :] < rp, prof, (pGro - pBG))
        
        kfac = self._soft_cutoff(r_use[None, :]) #Extra exponential cutoff
        prof  = prof * kfac
        prof  = np.where(r_use[None, :] <= R[:, None], prof, 0)

        #Handle dimensions so input dimensions are mirrored in the output
        if np.ndim(r) == 0: prof = np.squeeze(prof, axis=-1)
        if np.ndim(M) == 0: prof = np.squeeze(prof, axis=0)
        
        return prof


class CollisionlessMatter(AricoProfiles):
    __doc__ = (S19.CollisionlessMatter.__doc__.replace('Schneider', 'Arico')
               .replace('darkmatter : DarkMatter, optional', 'darkmatter : ModifiedDarkMatter, optional')
               .replace('default `DarkMatter` object', 'default `ModifiedDarkMatter` object')
               .replace('Default is 1e5.', 'Default is 10.'))
    
    def __init__(self, gas = None, stars = None, darkmatter = None, max_iter = 10, reltol = 1e-2, r_min_int = 1e-8, r_max_int = 1e1, r_steps = 5000, **kwargs):
        
        self.Gas   = gas
        self.Stars = stars
        self.DarkMatter = darkmatter
        
        if self.Gas is None: self.Gas = Gas(**kwargs) 
        if self.Stars is None: self.Stars = Stars(**kwargs)
        if self.DarkMatter is None: self.DarkMatter = ModifiedDarkMatter(**kwargs) #Arico uses modified DM as default
            
        #Stop any artificially cutoffs when doing the relaxation.
        #The profile will be cutoff at the very last step instead
        self.Gas.set_parameter('cutoff', 1000)
        self.Stars.set_parameter('cutoff', 1000)
        self.DarkMatter.set_parameter('cutoff', 1000)
            
        self.max_iter   = max_iter
        self.reltol     = reltol
        
        super().__init__(**kwargs, r_min_int = r_min_int, r_max_int = r_max_int, r_steps = r_steps)

    def _real(self, cosmo, r, M, a):

        r_use = np.atleast_1d(r)
        M_use = np.atleast_1d(M)

        if np.min(r) < self.r_min_int: 
            warnings.warn(f"Decrease integral lower limit, r_min_int ({self.r_min_int}) < minimum radius ({np.min(r)})", UserWarning)
        if np.max(r) > self.r_max_int: 
            warnings.warn(f"Increase integral upper limit, r_max_int ({self.r_max_int}) < maximum radius ({np.max(r)})", UserWarning)

        R = self.mass_def.get_radius(cosmo, M_use, a)/a #in comoving Mpc

        f_sg   = self.get_f_star_sat(M_use, a, cosmo)[:, None]
        f_dm   = 1 - cosmo.cosmo.params.Omega_b/cosmo.cosmo.params.Omega_m
        f_clm  = f_dm + f_sg
        
        rho_clm = np.ones([M_use.shape[0], r_use.shape[0]], dtype = float)
        for m_i in range(M_use.shape[0]):

            #Def radius sampling for doing iteration.
            #This is different from Schneider version, because we have to do everything
            #halo by halo due to the sharp truncation radius (which induces oscillations,
            #in the cubic interpolations otherwise). Make sure the lower bound is always
            #sufficiently wide though
            r_integral = np.geomspace(self.r_min_int, R[m_i], self.r_steps)
            safe_range = (r_integral > 2 * np.min(r_integral) )

            #The DarkMatter profile may already have the f_dm normalization, but
            #this doesn't matter since we anyway renormalize the profiles later so it
            #gets to M_clm(<R200c) = M_tot * f_clm
            rho_i      = self.DarkMatter.real(cosmo, r_integral, M_use[m_i], a)
            rho_cga    = self.Stars.real(cosmo, r_integral, M_use[m_i], a)
            rho_gas    = self.Gas.real(cosmo, r_integral, M_use[m_i], a)

            dlnr  = np.log(r_integral[1]) - np.log(r_integral[0])
            dV    = 4 * np.pi * r_integral**3 * dlnr
            M_i   = integrate.cumulative_simpson(dV * rho_i  , axis = -1, initial = 0) + dV[0] * rho_i[0]
            M_cga = integrate.cumulative_simpson(dV * rho_cga, axis = -1, initial = 0) + dV[0] * rho_cga[0]
            M_gas = integrate.cumulative_simpson(dV * rho_gas, axis = -1, initial = 0) + dV[0] * rho_gas[0]

            #Assume extrapolation is used only for r > r_max. In this case, the extrapolation
            #coefficients are just the integrated mass at r_max. Our r_min is sufficientyly
            #low that we will not suffer extrapolation errors there (and even if we do it
            #should not matter at all given the infinitesimal volume element)
            M_i_max   = M_i[-1]
            M_cga_max = M_cga[-1]
            M_gas_max = M_gas[-1]

            #Set Extrapolate = False. We only need to extrapolate if r > R200c, where profile should be 0
            #and mass should be M(<R200c) so we'll just set it to that
            ln_M_NFW = interpolate.PchipInterpolator(np.log(r_integral), np.log(M_i),   extrapolate = False)
            ln_M_cga = interpolate.PchipInterpolator(np.log(r_integral), np.log(M_cga), extrapolate = False)
            ln_M_gas = interpolate.PchipInterpolator(np.log(r_integral), np.log(M_gas), extrapolate = False)

            del M_cga, M_gas, rho_i, rho_cga, rho_gas

            relaxation_fraction = np.ones_like(M_i)            
            counter      = 0
            max_rel_diff = np.inf #Initializing variable at infinity
            
            while max_rel_diff > self.reltol:

                with np.errstate(over = 'ignore'):
                    r_f  = r_integral*relaxation_fraction
                    M_f1 = f_clm[m_i]*M_i
                    M_f2 = np.exp(ln_M_cga(np.log(r_f)))
                    M_f3 = np.exp(ln_M_gas(np.log(r_f)))
                    M_f  = (np.where(np.isfinite(M_f1), M_f1, f_clm[m_i] * M_i_max) + 
                            np.where(np.isfinite(M_f2), M_f2, M_cga_max) + 
                            np.where(np.isfinite(M_f3), M_f3, M_gas_max)
                            )

                #Solve for the relaxation fraction following Equation A11 in https://arxiv.org/pdf/1911.08471
                relaxation_fraction_new = 1 + self.a*(np.power(M_i/M_f, self.n) - 1)

                #Normalize so the relaxation is at 1 at R200c
                #then make sure no r_f is greater than R200c
                norm = np.interp(R[m_i], r_integral, relaxation_fraction_new)
                relaxation_fraction_new /= norm

                diff     = relaxation_fraction_new/relaxation_fraction - 1
                abs_diff = np.abs(diff)
                
                max_rel_diff = np.max(abs_diff[safe_range])
                
                relaxation_fraction = relaxation_fraction_new * 1 #Multiple to avoid pointer assignment

                counter += 1

                #Though we do a while loop, we break it off after 10 tries
                #this seems to work well enough. The loop converges
                #after two or three iterations.
                if (counter >= self.max_iter) & (max_rel_diff > self.reltol): 
                    
                    med_rel_diff = np.median(abs_diff[safe_range])
                    warn_text = ("Profile of halo index %d did not converge after %d tries. " % (m_i, counter) +
                                 "Max_diff = %0.5f, Median_diff = %0.5f. Try increasing max_iter." % (max_rel_diff, med_rel_diff)
                                )
                    
                    warnings.warn(warn_text, UserWarning)
                    break

            
            #Compute the relaxed DM profile, and the normalize so it 
            #has the right mass fraction within R200c.
            ln_M_clm  = np.log(f_clm[m_i]) + ln_M_NFW(np.log(r_integral/relaxation_fraction))
            ln_M_clm  = np.where(np.isfinite(ln_M_clm), ln_M_clm, 0)
            ln_M_clm += np.log(f_clm[m_i] * M_use[m_i]) - np.interp(np.log(R[m_i]), np.log(r_integral), ln_M_clm)
            
            log_M    = interpolate.CubicSpline(np.log(r_integral), ln_M_clm, extrapolate = False)
            log_der  = log_M.derivative(nu = 1)(np.log(r_integral))
            lin_der  = log_der * np.exp(ln_M_clm) / r_integral
            prof     = 1/(4*np.pi*r_integral**2) * lin_der
            prof     = interpolate.PchipInterpolator(np.log(r_integral), prof, extrapolate = False)(np.log(r_use))
            
            kfac = self._soft_cutoff(r_use) #Extra exponential cutoff
            prof = np.where(np.isnan(prof), 0, prof) * kfac
            prof = np.where(r_use <= R[m_i], prof, 0)

            rho_clm[m_i] = prof
        
        prof = rho_clm #Pointer just so naming is all consistent
        

        #Handle dimensions so input dimensions are mirrored in the output
        if np.ndim(r) == 0: prof = np.squeeze(prof, axis=-1)
        if np.ndim(M) == 0: prof = np.squeeze(prof, axis=0)

        return prof


class SatelliteStars(CollisionlessMatter):
    """Satellite-star density obtained by rescaling relaxed collisionless matter.

    The returned profile is the collisionless profile multiplied by
    ``f_sga / (1 - Omega_b/Omega_m + f_sga)``. Its constructor and model
    parameters are inherited from `CollisionlessMatter`.
    """

    def _real(self, cosmo, r, M, a):

        r_use  = np.atleast_1d(r)
        M_use  = np.atleast_1d(M)

        f_sg   = self.get_f_star_sat(M_use, a, cosmo)
        f_dm   = 1 - cosmo.cosmo.params.Omega_b/cosmo.cosmo.params.Omega_m
        f_clm  = f_dm + f_sg
        factor = (f_sg / f_clm)[:, None]

        #Evaluate on 1D arrays so the (M, r) shapes line up, then mirror the input dimensions
        prof   = super()._real(cosmo, r_use, M_use, a) * factor

        if np.ndim(r) == 0: prof = np.squeeze(prof, axis=-1)
        if np.ndim(M) == 0: prof = np.squeeze(prof, axis=0)

        return prof


class DarkMatterOnly(DarkMatter):
    """
    For Arico20, the DarkMatterOnly model includes just an NFW profile.
    There is no two-halo term. This class is simply a copy of the `DarkMatter` class.
    See that class for more details
    """

class DarkMatterBaryon(Gas):
    __doc__ = """
    One-halo Arico20 total matter profile.

    This convenience class directly sums the Arico20 `Gas`, `Stars`, and
    `CollisionlessMatter` components. It applies no additional global mass
    normalization and includes no two-halo term.

    Parameters
    ----------
    gas : Gas, optional
        Composite gas profile. Defaults to `Arico20.Gas(**kwargs)`.
    stars : Stars, optional
        Stellar profile. Defaults to `Arico20.Stars(**kwargs)`.
    collisionlessmatter : CollisionlessMatter, optional
        Relaxed collisionless profile. If omitted, explicitly supplied `gas` and `stars` are
        copied into the CLM; omitted components use its own defaults, including the default
        `ModifiedDarkMatter`. If that modified-dark-matter profile should use a custom
        bound-gas input, construct and pass an explicit CLM.
    **kwargs
        Shared Arico20 model parameters and base-profile settings.

    Use `DarkMatterBaryonwithLSS` to add a two-halo component.
    """

    def __init__(self, gas = None, stars = None, collisionlessmatter = None, **kwargs):
        
        
        self.Gas   = gas
        self.Stars = stars
        self.CollisionlessMatter = collisionlessmatter
        
        if self.Gas is None:        self.Gas        = Gas(**kwargs)        
        if self.Stars is None:      self.Stars      = Stars(**kwargs)
        if self.CollisionlessMatter is None:
            # CLM resets component cutoffs. Copy only caller inputs; unspecified
            # components retain the CLM's historical defaults.
            clm_components = {}
            if gas is not None: clm_components['gas'] = gas
            if stars is not None: clm_components['stars'] = stars
            clm_components = deepcopy(clm_components)
            self.CollisionlessMatter = CollisionlessMatter(**clm_components, **kwargs)

        self.myprof = self.Gas + self.Stars + self.CollisionlessMatter
        

class DarkMatterOnlywithLSS(AricoProfiles, S19.DarkMatterOnly):

    __doc__ = S19.DarkMatterOnly.__doc__.replace('SchneiderProfiles', 'AricoProfiles')

    def __init__(self, darkmatter = None, twohalo = None, **kwargs):
        
        self.DarkMatter = darkmatter
        self.TwoHalo    = twohalo

        if self.DarkMatter is None: self.DarkMatter = DarkMatter(**kwargs)
        if self.TwoHalo is None: self.TwoHalo = TwoHalo(**kwargs)

        AricoProfiles.__init__(self, **kwargs)


class DarkMatterBaryonwithLSS(DarkMatterBaryon):
    __doc__ = """
    Arico20 one-halo total matter profile plus a two-halo density term.

    The one-halo portion is the direct sum of the Arico20 gas, stellar, and
    collisionless profiles. The `twohalo` profile is then added. This wrapper
    does not apply the S19 global one-halo normalization.

    Parameters
    ----------
    gas : Gas, optional
        Composite gas profile; defaults to `Arico20.Gas(**kwargs)`.
    stars : Stars, optional
        Stellar profile; defaults to `Arico20.Stars(**kwargs)`.
    collisionlessmatter : CollisionlessMatter, optional
        Relaxed collisionless profile; defaults to `Arico20.CollisionlessMatter`. Explicitly
        supplied `gas` and `stars` are copied into the default CLM; omitted components use
        the CLM's own defaults, including the default `ModifiedDarkMatter`. If a custom gas
        profile must also be used as the bound-gas input to `ModifiedDarkMatter`, construct
        the CLM explicitly with `ModifiedDarkMatter(gas=custom_bound_gas, ...)` and pass it here.
    twohalo : TwoHalo, optional
        Two-halo profile; defaults to `Arico20.TwoHalo(**kwargs)`.
    darkmatter : DarkMatter or ModifiedDarkMatter, optional
        Used to construct the default `CollisionlessMatter`, and copied so its cutoff changes
        do not mutate the supplied object. Passing both `darkmatter` and an explicit
        `collisionlessmatter` is ambiguous and raises `ValueError`. If a custom
        `ModifiedDarkMatter` must use a custom bound-gas profile, construct it with
        `ModifiedDarkMatter(gas=custom_bound_gas, ...)` and pass it here. When using custom
        outer gas or stars, pass those same profiles too. An explicit CLM is useful when you
        need to configure the complete relaxed component; in that case omit `darkmatter` and
        include the desired dark-matter profile in the explicit CLM.
    **kwargs
        Shared Arico20 model parameters and base-profile settings.
    """

    def __init__(self, gas = None, stars = None, collisionlessmatter = None, darkmatter = None, twohalo = None, **kwargs):

        if collisionlessmatter is not None and darkmatter is not None:
            raise ValueError(
                "Pass either darkmatter or collisionlessmatter, not both. The "
                "darkmatter argument is used to construct the default Arico20 "
                "CollisionlessMatter; an explicit collisionlessmatter is authoritative."
            )
        
        self.Gas   = gas
        self.Stars = stars
        self.TwoHalo    = twohalo
        self.CollisionlessMatter = collisionlessmatter
        
        if self.Gas is None:        self.Gas        = Gas(**kwargs)        
        if self.Stars is None:      self.Stars      = Stars(**kwargs)
        if self.TwoHalo is None:    self.TwoHalo    = TwoHalo(**kwargs)
        if self.CollisionlessMatter is None:
            # Arico's CLM modifies component cutoffs. Copy only caller inputs;
            # unspecified components retain the historical CLM defaults.
            clm_components = {}
            if gas is not None: clm_components['gas'] = gas
            if stars is not None: clm_components['stars'] = stars
            if darkmatter is not None: clm_components['darkmatter'] = darkmatter
            clm_components = deepcopy(clm_components)
            self.CollisionlessMatter = CollisionlessMatter(**clm_components, **kwargs)

        self.myprof = self.Gas + self.Stars + self.CollisionlessMatter + self.TwoHalo
    

class Pressure(AricoProfiles):
    """
    Computes the pressure profile of gas in halos using a polytropic equation of state.

    This class extends `AricoProfiles` to model the pressure distribution of gas bound 
    to dark matter halos. The pressure is computed from the density of the bound gas 
    and its effective equation of state. The final profile is in units of comoving
    volume. Use a factor of 1/a^3 (not 1/a^4) to convert to physical pressure.

    Parameters
    ----------
    bound_gas_untruncated : BoundGasUntruncated, optional
        The Bound gas profile. It must extend beyond R200c so that we can
        assign realistic temperatures to the ejected gas as well. This is used
        only for computing the gas temperature
    gas : Gas, optional
        The actual gas profile; a sum of all different subcomponents
        relevant for the analysis
    **kwargs : dict
        Additional parameters passed to the parent class.

    Notes
    -----
    - This model calculates pressure from the bound gas density profile and an 
      effective polytropic equation of state.
    - We first use the bound gas to compute the temperature across all scales. Then
      this temperature is assigned to all the gas (not just bound gas). It is therefore
      important that the bound gas profile for this step is not truncated (even though 
      the fiducial profile IS truncated at R200c)

    The bound gas sets the polytropic temperature. The resulting pressure is
    then assigned to the full composite gas density:

    .. math::

        P_{\\text{BG}}(r) = P_0 \\rho_{\\text{BG}}(r)^{\\Gamma_{\\text{eff}}},
        \\qquad
        P_{\\text{gas}}(r) = \\rho_{\\text{gas}}(r)
        \\frac{P_{\\text{BG}}(r)}{\\rho_{\\text{BG}}(r)}.

    where:
    - \( P_0 \) is the pressure normalization, defined as:

      .. math::

          P_0 = 4\pi G \cdot \\frac{\\rho_c r_s^2}{\\rho_0^{\Gamma_{\\text{eff}} - 1}} 
          \cdot \left(1 - \\frac{1}{\Gamma_{\\text{eff}}}\\right)

      where:
      - \( \\rho_c \) is the characteristic density of the halo.
      - \( r_s \) is the scale radius.
      - \( \\rho_0 \) is the gas density at the halo center.
      - \( \Gamma_{\\text{eff}} \) is the effective polytropic index.

    - \( \\rho_{\\text{BG}}(r) \) is the untruncated bound-gas density profile.
    - \\( \\rho_{\\text{gas}}(r) \\) is the combined gas density profile.
    - The normalization includes the unit and scale-factor conversion used by the implementation.

    This implementation ensures consistency with large-scale gas behavior 
    and provides a physically motivated description of halo gas pressure.
    """

    def __init__(self, bound_gas_untruncated = None, gas = None, **kwargs):
        
        self.BoundGas = bound_gas_untruncated
        self.Gas      = gas

        if self.BoundGas is None: self.BoundGas = BoundGasUntruncated(**kwargs)  
        if self.Gas is None:      self.Gas      = Gas(**kwargs)        

        super().__init__(**kwargs)


    def _real(self, cosmo, r, M, a):


        r_use = np.atleast_1d(r)
        M_use = np.atleast_1d(M)

        R = self.mass_def.get_radius(cosmo, M_use, a)/a #in comoving Mpc

        c_M_relation = self._get_c_M_relation() #Diemer15 unless c_M_relation or cdelta is given

        #Get concentration values, and the effective equation of state, Gamma    
        c    = c_M_relation(cosmo, M_use, a)[:, None]
        c    = np.where(np.isfinite(c), c, 1) #Set default to r_s = R200c if c200c broken (normally for low mass obj in some cosmologies)
        r_s  = R[:, None]/c
        Norm = 4*np.pi*r_s**3 * (np.log(1 + c) - c/(1 + c))
        rhoc = M_use[:, None]/Norm
        xp   = c * self.theta_out
        Geff = 1 + ((1 + xp)*np.log(1 + xp) - xp) / ((1 + 3*xp) * np.log(1 + xp))
        
        #Normalization from Equation 5 in https://arxiv.org/pdf/2406.01672v1
        rho0  = self.BoundGas.real(cosmo, np.atleast_1d([0]), M_use, a) #To get normalization of gas profile
        P0    = (rhoc * r_s**2)/np.power(rho0, Geff - 1) * (1 - 1/Geff)
        P0    = P0 * 4*np.pi*G #Separate steps to avoid numerical precision issues
        P0    = P0 * (Msun_to_Kg * 1e3) / (Mpc_to_m * 1e2) #Convert to CGS. Using only one factor of Mpc_to_m is correct!
        P0    = P0 / a #This is so temperature piece of P = T x rho is always in physical units.

        #Now compute the pressure profile for the bound component 
        #But this component is extended beyond R200c (for now) 
        rhoBG = self.BoundGas.real(cosmo, r_use, M_use, a)
        rhoG  = self.Gas.real(cosmo, r_use, M_use, a)
        prof  = P0 * np.power(rhoBG, Geff)
        prof  = np.where(np.isfinite(prof), prof, 0) #Really happens when f_BG = 0 because of weird param space
        rhoBG = np.where(rhoBG > 0, rhoBG, np.inf) #So that 1/rhoBG is well-defined

        #Compute the temperature of the background gas alone
        #and then apply that temp to all gas in the halo.
        prof  = rhoG * (prof / rhoBG)
        
        kfac = self._soft_cutoff(r_use[None, :]) #Extra exponential cutoff
        prof  = prof * kfac

        #Handle dimensions so input dimensions are mirrored in the output
        if np.ndim(r) == 0: prof = np.squeeze(prof, axis=-1)
        if np.ndim(M) == 0: prof = np.squeeze(prof, axis=0)

        return prof
    

class NonThermalFrac(AricoProfiles):
    """
    Class for modeling the non-thermal pressure fraction profile in halos.

    This class extends `AricoProfiles` to compute the fraction of pressure in halos that 
    arises from non-thermal sources, such as turbulence and bulk motions. The profile is 
    based on a parametric model calibrated to simulations from Green+20, with two
    degrees of freedom.

    Notes
    -----
    - The non-thermal pressure fraction (\( f_{\\text{nt}} \)) is modeled as a function of 
      radius and halo mass, with redshift-dependent scaling.
    - The model is defined using the radius \( R_{200m} \), corresponding to the halo 
      boundary defined with respect to the matter overdensity.
    - The parameters of the model are calibrated to simulation results (e.g., Green et al. 2020).

    The non-thermal pressure fraction is given by:

    .. math::

        f_{\\text{nt}}(r) = 1 - A_{\\text{nt}} (1 + \\exp(-(x/b)^c)) 
        \\cdot \\left(\\frac{\\nu_M}{4.1}\\right)^{d / (1 + (x/e)^f)}

    where:
    - \( x = r / R_{200m} \)
    - \( A_{\\text{nt}} \) is a normalization factor that scales with redshift: 
      :math:`A_{\\rm nt}(z)=A_{\\rm nt,0}(1+z)^{\\alpha_{\\rm nt}}`, where `A_nt` is the normalization parameter.
    - \( \\nu_M = 1.686 / \\sigma(M_{200m}) \) is the peak height of the halo.
    - \( b, c, d, e, f \) are model constants derived in Green et al. (2020).
    """

    def _real(self, cosmo, r, M, a):
        
        r_use = np.atleast_1d(r)
        M_use = np.atleast_1d(M)

        z = 1/a - 1

        #They define the model with R200m, so gotta use that redefinition here.
        mdef  = ccl.halos.massdef.MassDef(200, 'matter')
        cnvrt = ccl.halos.mass_translator(mass_in = self.mass_def, mass_out = mdef, concentration = 'Diemer15')
        M200m = cnvrt(cosmo, M_use, a)
        R200m = mdef.get_radius(cosmo, M200m, a)/a #in comoving distance

        x = r_use/R200m[:, None]

        nu_M = 1.686/ccl.sigmaM(cosmo, M200m, a)
        nu_M = nu_M[:, None]

        #Using "A" so no conflict with scale factor above, "a".
        #We assign A the fiducial value from Green for reference, but
        #this gets rewriten later with the custom model from Arico for the amplitude
        A, b, c, d, e, f = 0.495, 0.719, 1.417,-0.166, 0.265, -2.116 #Values from Green20
        A    = self.A_nt * np.power(1 + z, self.alpha_nt) #We override the "a" param alone for more flexibility.
        x_over_e = np.where(x == 0, 1.0, x/e)
        x_power = np.power(x_over_e, f)
        x_power = np.where(x == 0, np.inf, x_power)
        nth  = 1 - A * (1 + np.exp(-(x/b)**c)) * (nu_M/4.1)**(d/(1 + x_power))
        prof = np.clip(nth, 0, 1)
        
        #Handle dimensions so input dimensions are mirrored in the output
        if np.ndim(r) == 0:
            prof = np.squeeze(prof, axis=-1)
        if np.ndim(M) == 0:
            prof = np.squeeze(prof, axis=0)

        return prof

class ThermalPressure(Gas):
    """
    Convenience class for combining Pressure and NonthermalFraction.

    This class simplifies calculations by leveraging the logic and methods of these individual 
    pressure and Nth components and combining their profiles into a single representation.
    """

    def __init__(self, **kwargs): self.myprof = Pressure(**kwargs) * (1 - NonThermalFrac(**kwargs))


class Temperature(AricoProfiles):
    """
    Class for modeling the temperature profile of gas in halos.

    This class extends `AricoProfiles` to compute the temperature profile of gas, 
    based on the ideal gas law, using the pressure and gas density profiles. The output
    is a physical temperature (not in any comoving unit)

    Parameters
    ----------
    pressure : Pressure, optional
        Instance of the `Pressure` class representing the gas pressure profile. 
        If not provided, a default `Pressure` object is created, accounting for 
        non-thermal pressure using `NonThermalFrac`.
    gas : Gas, optional
        Instance of the composite `Gas` profile used for the number-density
        term. If omitted, a default `Gas` object is created from the bound,
        ejected, and reaccreted gas components.
    **kwargs
        Additional arguments passed to initialize the parent `AricoProfiles` class 
        and associated components.

    Notes
    -----
    - The real-space temperature uses the temperature inferred from the
      untruncated bound-gas pressure model, then applies that temperature to
      the full composite gas density:

      .. math::

          T(r) = \\frac{P_{\\rm BG}(r)}{n_{\\rm BG}(r) k_B}

      where:
      - P_BG(r) is the pressure inferred from the bound-gas profile.
      - n_BG(r) is the bound-gas number density.
      - \( k_B \) is the Boltzmann constant.

    - The projected temperature is the ratio of projected pressure to
      projected composite gas number density, so it is a density-weighted
      line-of-sight average in K.
    """

    def __init__(self, pressure = None, gas = None, **kwargs):
        
        self.Pressure = pressure
        self.Gas      = gas
        
        if self.Pressure is None: self.Pressure = ThermalPressure(**kwargs)
        if self.Gas is None:      self.Gas      = Gas(**kwargs)
            
        super().__init__(**kwargs)
        
    
    def _real(self, cosmo, r, M, a):
        
        P   = self.Pressure.real(cosmo, r, M, a)
        n   = self.Gas.real(cosmo, r, M, a) / (self.mean_molecular_weight * m_p) / (Mpc_to_m * m_to_cm)**3
        
        #We'll have instances of n == 0, which isn't a problem so let's ignore
        #warnings of divide errors, because we know they happen here.
        #Instead we will fix them by replacing the temperature with 0s,
        #since there is no gas in those regions to use anyway.
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            prof = P/(n * kb_cgs)
            prof = np.where(n == 0, 0, prof)
        
        return prof
    

    def projected(self, cosmo, r, M, a):
        
        P   = self.Pressure.projected(cosmo, r, M, a)
        n   = self.Gas.projected(cosmo, r, M, a) / (self.mean_molecular_weight * m_p) / (Mpc_to_m * m_to_cm)**3

        #We'll have instances of n == 0, which isn't a problem so let's ignore
        #warnings of divide errors, because we know they happen here.
        #Instead we will fix them by replacing the temperature with 0s,
        #since there is no gas in those regions to use anyway.
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            prof = P/(n * kb_cgs)
            prof = np.where(n == 0, 0, prof)

        return prof
    

class BoundGasDeprecated(AricoProfiles):
    """
    Deprecated class for modeling the bound gas density profile in halos.

    This class extends `AricoProfiles` to compute the density profile of bound gas within halos, 
    based on an earlier formulation. The profile incorporates both hydrostatic equilibrium 
    and a cutoff at the virial radius. It is a deprecated model in the Arico framework, and newer 
    implementations such as `BoundGas` should be used.

    Notes
    -----
    - The bound gas fraction (\( f_{\\text{bg}} \)) is calculated by accounting for the stellar fraction 
      and the total baryon fraction, scaled by a mass-dependent factor.
    - The profile transitions between a hydrostatic regime (defined by \( r / \\sqrt{\epsilon_{\\text{hydro}}} \)) 
      and an outer profile proportional to \( (1 + x)^{-2} \), ensuring continuity at the transition radius.
    - The normalization is computed by integrating the profile within the virial radius.

    The density profile is given by:

    .. math::

        \\rho_{\\text{bg}}(r) = 
        \\begin{cases} 
        \\frac{\\ln(1 + x)}{x}^{\\Gamma_{\\text{eff}}}, & r < R / \\epsilon \\\\ 
        y_1 \\cdot \\frac{1}{x (1 + x)^2}, & r \\geq R / \\epsilon \\\\ 
        0, & r > R
        \\end{cases}

    where:
    - \( x = r / r_s \), and \( r_s = R / c \) is the scale radius.
    - \( \\Gamma_{\\text{eff}} \) is the effective equation of state.
    - \( y_1 \) is a normalization factor ensuring continuity at \( R / \\epsilon \).
    - The profile is normalized by integrating over a range of radii to ensure mass conservation.

    The core ratio ``ln(1 + x) / x`` is evaluated at its continuous limit of 1
    at the origin.

    Deprecation Warning
    --------------------
    This class represents an old version of the bound gas profile from Arico 2020. 
    Please use the latest Arico model, found in `BoundGas`.
    """

    def _real(self, cosmo, r, M, a):


        r_use = np.atleast_1d(r)
        M_use = np.atleast_1d(M)

        R = self.mass_def.get_radius(cosmo, M_use, a)/a #in comoving Mpc

        f_cg  = self.get_f_star_cen(M_use, a, cosmo)
        f_bar = cosmo.cosmo.params.Omega_b/cosmo.cosmo.params.Omega_m
        f_bg  = (f_bar - f_cg) / (1 + np.power(self.M_c/M_use, self.beta))
        f_bg  = f_bg[:, None]
        
        c_M_relation = self._get_c_M_relation() #Diemer15 unless c_M_relation or cdelta is given
            
        c    = c_M_relation(cosmo, M_use, a)
        c    = np.where(np.isfinite(c), c, 1) #Set default to r_s = R200c if c200c broken (normally for low mass obj in some cosmologies)
        r_s  = (R/c)[:, None]
        eps  = self.epsilon_hydro
        e5   = c[:, None] / eps
        Geff = (
            (1 + 3*c/eps) * np.log(1 + c/eps)
            / ((1 + c/eps)*np.log(1 + c/eps) - c/eps)
        )[:, None]
        y1   = np.power(np.log(1 + e5)/e5, Geff) * (e5*(1 + e5)**2) #Set y1 based on continuity
        
        #Integrate over wider region in radii to get normalization of gas profile
        #Only go till 10Mpc since profile is cut at R200c
        r_integral = np.geomspace(self.r_min_int, self.r_max_int, self.r_steps)
        x_integral = r_integral / r_s

        u_integral = np.power(np.log(1 + x_integral)/x_integral, Geff)
        v_integral = y1 * np.power(1 + x_integral, -2)/x_integral
        y_integral = np.where(
            r_integral[None, :] < (R/eps)[:, None], u_integral, v_integral
        )
        y_integral = np.where(r_integral[None, :] > R[:, None], 0, y_integral)
        Norm       = integrate.trapezoid(4 * np.pi * r_integral**2 * y_integral, r_integral, axis = -1)[:, None]

        del r_integral, x_integral, u_integral, v_integral, y_integral

        #Now define the actual profile
        x = r_use / r_s
        ratio = np.divide(
            np.log1p(x), x,
            out=np.ones_like(x, dtype=float), where=x != 0,
        )
        u = np.power(ratio, Geff)
        x_outer = np.where(x == 0, 1.0, x)
        v = y1 * np.power(1 + x_outer, -2)/x_outer
        
        prof  = np.where(r_use[None, :] < (R/eps)[:, None], u, v)
        prof  = np.where(r_use[None, :] > R[:, None], 0, prof)
        prof  = f_bg * M_use[:, None] * prof / Norm

        kfac = self._soft_cutoff(r_use[None, :]) #Extra exponential cutoff
        prof *= kfac

        #Handle dimensions so input dimensions are mirrored in the output
        if np.ndim(r) == 0: prof = np.squeeze(prof, axis=-1)
        if np.ndim(M) == 0: prof = np.squeeze(prof, axis=0)

        return prof
