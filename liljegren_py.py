"""Pure-Python port of the Liljegren et al. (2008) WBGT model (natural wet-bulb and black-globe temperatures from
standard meteorological data), following the reference C implementation by J. C. Liljegren (Argonne National
Laboratory, WBGT v1.1, 2008). Equations, constants and iteration scheme are as in the reference code; the solar
zenith angle uses the NOAA solar-position approximation. Vectorised over time steps.

Liljegren, J.C.; Carhart, R.A.; Lawday, P.; Tschopp, S.; Sharp, R. Modeling the wet bulb globe temperature using
standard meteorological measurements. J. Occup. Environ. Hyg. 2008, 5, 645-655."""
import numpy as np

STEFANB = 5.6696e-8; CP = 1003.5; M_AIR = 28.97; M_H2O = 18.015; RATIO = CP * M_AIR / M_H2O
R_GAS = 8314.34; R_AIR = R_GAS / M_AIR; PR = CP / (CP + 1.25 * R_AIR)
EMIS_WICK, ALB_WICK, D_WICK, L_WICK = 0.95, 0.4, 0.007, 0.0254
EMIS_GLOBE, ALB_GLOBE = 0.95, 0.05
EMIS_SFC, ALB_SFC = 0.999, 0.45
CZA_MIN, NORMSOLAR_MAX, MIN_SPEED, CONV, MAX_ITER = 0.00873, 0.85, 0.13, 0.02, 50
SOLAR_CONST = 1367.0


def esat(tk):                      # saturation vapour pressure over water (mb), Buck (1981) with 1.004 enhancement
    return 1.004 * 6.1121 * np.exp(17.502 * (tk - 273.15) / (tk - 32.18))


def dew_point(e):
    z = np.log(e / (6.1121 * 1.004)); return 273.15 + 240.97 * z / (17.502 - z)


def emis_atm(tk, rh):
    return 0.575 * (rh * esat(tk)) ** 0.143


def evap(tk):
    return (313.15 - tk) / 30.0 * (-71100.0) + 2.4073e6


def viscosity(tk):
    tr = tk / 97.0; omega = (tr - 2.9) / 0.4 * (-0.034) + 1.048
    return 2.6693e-6 * np.sqrt(M_AIR * tk) / (3.617 ** 2 * omega)


def thermal_cond(tk):
    return (CP + 1.25 * R_AIR) * viscosity(tk)


def diffusivity(tk, p):
    pc13 = (36.4 * 218.0) ** (1 / 3); tc512 = (132.0 * 647.3) ** (5 / 12); tc12 = np.sqrt(132.0 * 647.3)
    mmix = np.sqrt(1 / M_AIR + 1 / M_H2O)
    return 3.640e-4 * (tk / tc12) ** 2.334 * pc13 * tc512 * mmix / (p / 1013.25) * 1e-4


def h_sphere(d, tk, p, v):
    rho = p * 100.0 / (R_AIR * tk); re = v * rho * d / viscosity(tk)
    return (2.0 + 0.6 * np.sqrt(re) * PR ** 0.3333) * thermal_cond(tk) / d


def h_cylinder(d, tk, p, v):
    rho = p * 100.0 / (R_AIR * tk); re = v * rho * d / viscosity(tk)
    return 0.281 * re ** (1 - 0.4) * PR ** (1 - 0.56) * thermal_cond(tk) / d


def solar_geometry(doy, hour_utc, lat, lon):
    """Cosine of solar zenith angle and Earth-Sun distance (AU), NOAA approximation."""
    g = 2 * np.pi / 365 * (doy - 1 + (hour_utc - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    tst = hour_utc * 60 + eqt + 4 * lon
    ha = np.radians(tst / 4 - 180)
    la = np.radians(lat)
    cza = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    dist = 1.00011 + 0.034221 * np.cos(g) + 0.00128 * np.sin(g) + 0.000719 * np.cos(2 * g) + 0.000077 * np.sin(2 * g)
    return cza, 1 / np.sqrt(dist)


def solar_params(solar, cza, dist):
    toa = SOLAR_CONST * np.maximum(0, cza) / dist ** 2
    toa = np.where(cza < CZA_MIN, 0.0, toa)
    norm = np.where(toa > 0, np.minimum(solar / np.where(toa > 0, toa, 1), NORMSOLAR_MAX), 0.0)
    solar = np.where(toa > 0, norm * toa, 0.0)
    with np.errstate(divide="ignore"):
        fdir = np.where(norm > 0, np.clip(np.exp(3 - 1.34 * norm - 1.65 / np.where(norm > 0, norm, 1)), 0, 0.9), 0.0)
    return solar, fdir


def t_globe(tk, rh, p, v, solar, fdir, cza, d_globe=0.15):
    tsfc = tk; prev = tk.copy(); new = tk.copy(); done = np.zeros(tk.shape, bool)
    czs = np.maximum(cza, CZA_MIN)
    for _ in range(MAX_ITER):
        tref = 0.5 * (prev + tk)
        h = h_sphere(d_globe, tref, p, v)
        new = (0.5 * (emis_atm(tk, rh) * tk ** 4 + EMIS_SFC * tsfc ** 4) - h / (STEFANB * EMIS_GLOBE) * (prev - tk)
               + solar / (2 * STEFANB * EMIS_GLOBE) * (1 - ALB_GLOBE) * (fdir * (1 / (2 * czs) - 1) + 1 + ALB_SFC)) ** 0.25
        done |= np.abs(new - prev) < CONV
        prev = np.where(done, prev, 0.9 * prev + 0.1 * new)
        if done.all(): break
    return np.where(done, new - 273.15, np.nan)


def t_wetbulb(tk, rh, p, v, solar, fdir, cza, rad=True):
    tsfc = tk; sza = np.arccos(np.clip(cza, -1, 1)); eair = rh * esat(tk)
    prev = dew_point(eair); new = prev.copy(); done = np.zeros(tk.shape, bool)
    for _ in range(MAX_ITER):
        tref = 0.5 * (prev + tk)
        heat = 0.0
        if rad:
            fatm = (STEFANB * EMIS_WICK * (0.5 * (emis_atm(tk, rh) * tk ** 4 + EMIS_SFC * tsfc ** 4) - prev ** 4)
                    + (1 - ALB_WICK) * solar * ((1 - fdir) * (1 + 0.25 * D_WICK / L_WICK)
                                                + fdir * (np.tan(sza) / np.pi + 0.25 * D_WICK / L_WICK) + ALB_SFC))
            heat = fatm / h_cylinder(D_WICK, tref, p, v)
        ewick = esat(prev); rho = p * 100.0 / (R_AIR * tref)
        sc = viscosity(tref) / (rho * diffusivity(tref, p))
        new = tk - evap(tref) / RATIO * (ewick - eair) / (p - ewick) * (PR / sc) ** 0.56 + heat
        done |= np.abs(new - prev) < CONV
        prev = np.where(done, prev, 0.9 * prev + 0.1 * new)
        if done.all(): break
    return np.where(done, new - 273.15, np.nan)


def wbgt(doy, minutes_local, Ta, RH, S, v, lat=24.71, lon=46.68, utc_offset=3.0, pres=940.0, d_globe=0.15):
    """Outdoor WBGT. doy: day of year; minutes_local: minutes after local midnight; Ta (degC); RH (%);
    S: global horizontal irradiance (W/m2); v: 2-m wind speed (m/s). Returns (Tg, Tnwb, Tpsy, WBGT) in degC."""
    Ta = np.asarray(Ta, float); tk = Ta + 273.15; rh = np.asarray(RH, float) / 100.0
    v = np.maximum(np.asarray(v, float), MIN_SPEED); p = np.full(tk.shape, pres)
    hour_utc = np.asarray(minutes_local, float) / 60 - utc_offset - 0.5 / 60     # centred on the 1-min average
    cza, dist = solar_geometry(doy, hour_utc, lat, lon)
    solar, fdir = solar_params(np.asarray(S, float), cza, dist)
    tg = t_globe(tk, rh, p, v, solar, fdir, cza, d_globe)
    tnw = t_wetbulb(tk, rh, p, v, solar, fdir, cza, True)
    tpsy = t_wetbulb(tk, rh, p, v, solar, fdir, cza, False)
    return tg, tnw, tpsy, 0.1 * Ta + 0.2 * tg + 0.7 * tnw


def wbgt_indoor_radiant(Ta, RH, v, radiant_wm2, pres=1013.25, d_globe=0.15):
    """Chamber with radiant lamps: same globe and natural wet-bulb balance, radiant load treated as diffuse
    (fdir = 0) irradiance; with no radiant load this reduces to the indoor natural wet-bulb and globe."""
    Ta = np.asarray(Ta, float); tk = Ta + 273.15; rh = np.asarray(RH, float) / 100.0
    v = np.maximum(np.asarray(v, float), MIN_SPEED); p = np.full(tk.shape, pres)
    S = np.asarray(radiant_wm2, float); fdir = np.zeros(tk.shape); cza = np.ones(tk.shape)
    tg = t_globe(tk, rh, p, v, S, fdir, cza, d_globe)
    tnw = t_wetbulb(tk, rh, p, v, S, fdir, cza, True)
    return tg, tnw, np.where(S > 0, 0.1 * Ta + 0.2 * tg + 0.7 * tnw, 0.7 * tnw + 0.3 * tg)
