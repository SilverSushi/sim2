from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import torch
import matplotlib.pyplot as plt

CONFIG = {
    "time_s": {
        "t_end_s": 24.0 * 3600.0,  # total simulation time (s)
        "output_dt_s": 300.0,  # output interval and implicit time step (s)
    },
    "layers": {
        "SC": {"thickness_cm": 0.002, "nodes": 20, "diffusion_cm2_s": 1.0e-10},  # stratum corneum
        "EP": {"thickness_cm": 0.008, "nodes": 20, "diffusion_cm2_s": 1.0e-8},  # viable epidermis
        "DE": {"thickness_cm": 0.15, "nodes": 60, "diffusion_cm2_s": 3.0e-7},  # dermis
    },
    "boundary": {
        "m0_ug_cm2": 100.0,  # initial surface mass per area (ug/cm^2)
        "k_release_s": 3.0e-5,  # surface reservoir decay rate (1/s)
        "film_thickness_cm": 0.002,  # effective surface film thickness (cm)
    },
    "earth": {
        "k_sc_ep": 0.3,  # SC->EP partition coefficient
        "k_ep_de": 1.2,  # EP->DE partition coefficient
        "k_clear_cm_s": 1.0e-4,  # dermis clearance rate to blood (cm/s)
        "hydration_factor": 1.0,  # SC diffusivity multiplier
    },
    "moon": {
        "diffusion_scale": {"SC": 0.6, "EP": 0.8, "DE": 0.9},  # D_i multipliers
        "k_clear_scale": 0.5,  # clearance multiplier
        "hydration_factor": 0.7,  # SC hydration multiplier
    },
}

@dataclass
class Layer:
    name: str
    thickness_cm: float
    nodes: int
    diffusion_cm2_s: float

@dataclass
class BoundaryCondition:
    m0_ug_cm2: float
    k_release_s: float
    film_thickness_cm: float

@dataclass
class Scenario:
    name: str
    layers: List[Layer]
    k_sc_ep: float
    k_ep_de: float
    k_clear_cm_s: float
    hydration_factor: float
    bc: BoundaryCondition

@dataclass
class SimulationResult:
    name: str
    time_s: np.ndarray
    avg_sc: np.ndarray
    avg_ep: np.ndarray
    avg_de: np.ndarray
    flux_dermis: np.ndarray
    m_abs_ug_cm2: np.ndarray
    m_surface_ug_cm2: np.ndarray

def surface_reservoir(t: float, bc: BoundaryCondition) -> Tuple[float, float]:
    m_surface = bc.m0_ug_cm2 * math.exp(-bc.k_release_s * t)
    c_surface = m_surface / bc.film_thickness_cm
    return m_surface, c_surface

def build_grid(layers: List[Layer]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dx_list: List[float] = []
    d_list: List[float] = []
    layer_id_list: List[int] = []

    for idx, layer in enumerate(layers):
        dx = layer.thickness_cm / layer.nodes
        dx_list.extend([dx] * layer.nodes)
        d_list.extend([layer.diffusion_cm2_s] * layer.nodes)
        layer_id_list.extend([idx] * layer.nodes)

    dx_arr = np.array(dx_list, dtype=float)
    d_arr = np.array(d_list, dtype=float)
    layer_id_arr = np.array(layer_id_list, dtype=int)
    x_centers = np.cumsum(dx_arr) - 0.5 * dx_arr

    return x_centers, dx_arr, d_arr, layer_id_arr


def simulate(scn: Scenario, t_end_s: float, output_dt_s: float, device: str) -> SimulationResult:
    print(f"[simulate] scenario={scn.name} device={device}")
    _, dx, d, layer_id = build_grid(scn.layers)
    n = len(dx)

    d = d.copy()
    for i in range(n):
        if scn.layers[layer_id[i]].name == "SC":
            d[i] *= scn.hydration_factor

    dt = output_dt_s
    steps = int(math.ceil(t_end_s / dt))
    print(f"[simulate] scenario={scn.name} dt={dt:.4e} steps={steps}")

    times = [0.0]
    avg_sc = [0.0]
    avg_ep = [0.0]
    avg_de = [0.0]
    flux_dermis = [0.0]
    m_abs = [0.0]
    m_surface = [scn.bc.m0_ug_cm2]

    torch_device = torch.device(device)
    dtype = torch.float64

    dx_t = torch.tensor(dx, dtype=dtype, device=torch_device)
    c = torch.zeros(n, dtype=dtype, device=torch_device)

    k_part = np.ones(n - 1, dtype=float)
    for i in range(n - 1):
        if layer_id[i] == 0 and layer_id[i + 1] == 1:
            k_part[i] = scn.k_sc_ep
        elif layer_id[i] == 1 and layer_id[i + 1] == 2:
            k_part[i] = scn.k_ep_de

    denom = 0.5 * dx[1:] + 0.5 * dx[:-1] * (d[1:] * k_part / d[:-1])

    a = np.zeros(n, dtype=float)
    b = np.zeros(n, dtype=float)
    c_up = np.zeros(n, dtype=float)

    surf_coeff = d[0] / (0.5 * dx[0])
    b[0] = (-surf_coeff) / dx[0] + (-d[1] * k_part[0] / denom[0]) / dx[0]
    c_up[0] = (d[1] / denom[0]) / dx[0]

    for i in range(1, n - 1):
        a[i] = (d[i] * k_part[i - 1] / denom[i - 1]) / dx[i]
        b[i] = (-d[i] / denom[i - 1] - d[i + 1] * k_part[i] / denom[i]) / dx[i]
        c_up[i] = (d[i + 1] / denom[i]) / dx[i]

    a[-1] = (d[-1] * k_part[-1] / denom[-1]) / dx[-1]
    b[-1] = (-d[-1] / denom[-1] - scn.k_clear_cm_s) / dx[-1]

    a_t = torch.tensor(a, dtype=dtype, device=torch_device)
    b_t = torch.tensor(b, dtype=dtype, device=torch_device)
    c_t = torch.tensor(c_up, dtype=dtype, device=torch_device)

    lower = -dt * a_t[1:]
    diag = 1.0 - dt * b_t
    upper = -dt * c_t[:-1]

    next_output = output_dt_s
    absorbed = 0.0

    for step in range(1, steps + 1):
        t = step * dt
        m_surf, c_surf = surface_reservoir(t, scn.bc)

        rhs = c.clone()
        rhs[0] = rhs[0] + dt * (surf_coeff / dx[0]) * c_surf
        c = solve_tridiagonal(lower, diag, upper, rhs)
        c = torch.clamp(c, min=0.0)

        flux_end = scn.k_clear_cm_s * c[-1]
        absorbed += float(flux_end) * dt

        if step == 1 or step == steps or step % max(1, steps // 10) == 0:
            print(
                f"[simulate] scenario={scn.name} step={step}/{steps} "
                f"t_h={t/3600.0:.2f} c_end={float(c[-1]):.4e} "
                f"flux_end={float(flux_end):.4e} absorbed={absorbed:.4e}"
            )

        if t + 1e-12 >= next_output or step == steps:
            times.append(t)
            avg_sc.append(layer_average_torch(c, dx_t, layer_id, 0))
            avg_ep.append(layer_average_torch(c, dx_t, layer_id, 1))
            avg_de.append(layer_average_torch(c, dx_t, layer_id, 2))
            flux_dermis.append(float(flux_end))
            m_abs.append(absorbed)
            m_surface.append(m_surf)
            next_output += output_dt_s

    return SimulationResult(
        name=scn.name,
        time_s=np.array(times),
        avg_sc=np.array(avg_sc),
        avg_ep=np.array(avg_ep),
        avg_de=np.array(avg_de),
        flux_dermis=np.array(flux_dermis),
        m_abs_ug_cm2=np.array(m_abs),
        m_surface_ug_cm2=np.array(m_surface),
    )


def layer_average(c: np.ndarray, dx: np.ndarray, layer_id: np.ndarray, layer_idx: int) -> float:
    mask = layer_id == layer_idx
    if not np.any(mask):
        return 0.0
    return float(np.sum(c[mask] * dx[mask]) / np.sum(dx[mask]))


def layer_average_torch(
    c: torch.Tensor, dx: torch.Tensor, layer_id: np.ndarray, layer_idx: int
) -> float:
    mask = layer_id == layer_idx
    if not bool(mask.any()):
        return 0.0
    idx = torch.tensor(np.where(mask)[0], dtype=torch.int64, device=c.device)
    return float((c[idx] * dx[idx]).sum() / dx[idx].sum())


def solve_tridiagonal(
    lower: torch.Tensor, diag: torch.Tensor, upper: torch.Tensor, rhs: torch.Tensor
) -> torch.Tensor:
    n = diag.shape[0]
    c_prime = torch.empty(n - 1, dtype=diag.dtype, device=diag.device)
    d_prime = torch.empty(n, dtype=diag.dtype, device=diag.device)

    c_prime[0] = upper[0] / diag[0]
    d_prime[0] = rhs[0] / diag[0]

    for i in range(1, n - 1):
        denom = diag[i] - lower[i - 1] * c_prime[i - 1]
        c_prime[i] = upper[i] / denom
        d_prime[i] = (rhs[i] - lower[i - 1] * d_prime[i - 1]) / denom

    denom = diag[n - 1] - lower[n - 2] * c_prime[n - 2]
    d_prime[n - 1] = (rhs[n - 1] - lower[n - 2] * d_prime[n - 2]) / denom

    x = torch.empty(n, dtype=diag.dtype, device=diag.device)
    x[n - 1] = d_prime[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]

    return x

def make_earth_scenario() -> Scenario:
    layer_cfg = CONFIG["layers"]
    layers = [
        Layer("SC", **layer_cfg["SC"]),
        Layer("EP", **layer_cfg["EP"]),
        Layer("DE", **layer_cfg["DE"]),
    ]

    bc = BoundaryCondition(**CONFIG["boundary"])

    earth_cfg = CONFIG["earth"]

    return Scenario(
        name="Earth",
        layers=layers,
        k_sc_ep=earth_cfg["k_sc_ep"],
        k_ep_de=earth_cfg["k_ep_de"],
        k_clear_cm_s=earth_cfg["k_clear_cm_s"],
        hydration_factor=earth_cfg["hydration_factor"],
        bc=bc,
    )


def make_lunar_scenario(earth: Scenario) -> Scenario:
    moon_cfg = CONFIG["moon"]
    layers = [
        Layer(layer.name, layer.thickness_cm, layer.nodes, layer.diffusion_cm2_s)
        for layer in earth.layers
    ]

    for layer in layers:
        layer.diffusion_cm2_s *= moon_cfg["diffusion_scale"][layer.name]

    return Scenario(
        name="Moon",
        layers=layers,
        k_sc_ep=earth.k_sc_ep,
        k_ep_de=earth.k_ep_de,
        k_clear_cm_s=earth.k_clear_cm_s * moon_cfg["k_clear_scale"],
        hydration_factor=moon_cfg["hydration_factor"],
        bc=earth.bc,
    )


def save_results_csv(prefix: str, result: SimulationResult) -> None:
    data = np.column_stack(
        [
            result.time_s,
            result.avg_sc,
            result.avg_ep,
            result.avg_de,
            result.flux_dermis,
            result.m_abs_ug_cm2,
            result.m_surface_ug_cm2,
        ]
    )
    header = (
        "time_s,avg_sc,avg_ep,avg_de,flux_dermis,"
        "m_abs_ug_cm2,m_surface_ug_cm2"
    )
    np.savetxt(f"{prefix}.csv", data, delimiter=",", header=header, comments="")


def plot_results(results: List[SimulationResult]) -> None:
    if plt is None:
        return

    plt.figure(figsize=(10, 6))
    for res in results:
        plt.plot(res.time_s / 3600.0, res.avg_sc, label=f"SC {res.name}")
    plt.ylabel("Avg concentration in SC (ug/cm^3)")

    plt.figure(figsize=(10, 6))
    for res in results:
        plt.plot(res.time_s / 3600.0, res.avg_ep, label=f"EP {res.name}")
    plt.ylabel("Avg concentration in EP (ug/cm^3)")

    plt.figure(figsize=(10, 6))
    for res in results:
        plt.plot(res.time_s / 3600.0, res.avg_de, label=f"DE {res.name}")
    plt.ylabel("Avg concentration in DE (ug/cm^3)")

    plt.figure(figsize=(10, 6))
    for res in results:
        plt.plot(res.time_s / 3600.0, res.flux_dermis, label=f"Flux {res.name}")
    plt.ylabel("Dermis flux to blood (ug/cm^2/s)")

    plt.figure(figsize=(10, 6))
    for res in results:
        plt.plot(res.time_s / 3600.0, res.m_abs_ug_cm2, label=f"Absorbed {res.name}")
    plt.ylabel("Cumulative absorbed (ug/cm^2)")

    plt.figure(figsize=(10, 6))
    for res in results:
        plt.plot(res.time_s / 3600.0, res.m_surface_ug_cm2, label=f"Surface {res.name}")
    plt.ylabel("Surface mass remaining (ug/cm^2)")

    for fig_num in plt.get_fignums():
        plt.figure(fig_num)
        plt.xlabel("Time (h)")
        plt.legend()
        plt.tight_layout()

    plt.show()


def main() -> None:
    earth = make_earth_scenario()
    moon = make_lunar_scenario(earth)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[main] device={device}")

    t_end_s = CONFIG["time_s"]["t_end_s"]
    output_dt_s = CONFIG["time_s"]["output_dt_s"]

    earth_res = simulate(earth, t_end_s, output_dt_s, device)
    moon_res = simulate(moon, t_end_s, output_dt_s, device)

    save_results_csv("sim2_earth", earth_res)
    save_results_csv("sim2_moon", moon_res)

    plot_results([earth_res, moon_res])


if __name__ == "__main__":
    main()
