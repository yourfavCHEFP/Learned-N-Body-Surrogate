"""
scripts/setup_real_systems.py

Converts NASA Exoplanet Archive data into REBOUND simulations for known
multi-planet systems (TRAPPIST-1, Kepler-90, etc.).

Two properties the earlier version lacked, both of which made its output
unusable downstream:

  * It saved ``positions``/``velocities``/``masses`` but not ``G``, so every
    consumer had to assume one. ``dataset.load_trajectory`` warns and falls back
    to REBOUND's yr/AU/Msun value, which silently mislabels any trajectory
    produced in other units.
  * It drew each planet's initial orbital phase from the global numpy RNG, so
    two runs of the same command produced different trajectories with no record
    of which one was analysed. The phase is now drawn from a seeded generator.

Paths resolve through ``nbody_surrogate.paths`` so the script can be run from
any directory.

Usage:
    python scripts/setup_real_systems.py
    python scripts/setup_real_systems.py --systems TRAPPIST-1 Kepler-11 --seed 0
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import rebound

from nbody_surrogate.paths import simulated_dir

TARGET_SYSTEMS = [
    "TRAPPIST-1",
    "Kepler-90",
    "HD 10180",
    "Kepler-11",
    "HR 8799",
]

SOLAR_MASS_PER_JUPITER_MASS = 0.000954588
SOLAR_MASS_PER_EARTH_MASS = 3.003e-6


def setup_system_simulation(system_name: str, df: pd.DataFrame, rng: np.random.Generator):
    """Build a REBOUND simulation for one system, or return (None, None)."""
    mask = df["hostname"].astype(str).str.strip().str.lower() == system_name.strip().lower()
    system_planets = df[mask].copy()

    if len(system_planets) == 0:
        print(f"No planets found for system {system_name}")
        return None, None

    system_planets = system_planets.sort_values("pl_orbsmax")
    star_mass = float(system_planets.iloc[0]["st_mass"])

    print(f"\nSetting up {system_name}:")
    print(f"  Host star mass: {star_mass:.3f} Msun")
    print(f"  Planets found: {len(system_planets)}")

    sim = rebound.Simulation()
    sim.units = ("AU", "Msun", "yr")
    sim.integrator = "whfast"
    sim.dt = 0.01
    sim.add(m=star_mass)

    for _, planet in system_planets.iterrows():
        name = planet["pl_name"]
        semi_major = float(planet["pl_orbsmax"])

        if pd.notna(planet["pl_bmassj"]):
            mass = float(planet["pl_bmassj"]) * SOLAR_MASS_PER_JUPITER_MASS
        elif pd.notna(planet["pl_bmasse"]):
            mass = float(planet["pl_bmasse"]) * SOLAR_MASS_PER_EARTH_MASS
        else:
            continue

        eccentricity = float(planet["pl_orbeccen"]) if pd.notna(planet["pl_orbeccen"]) else 0.0
        inclination = (
            np.deg2rad(float(planet["pl_orbeccen"])) if pd.notna(planet["pl_orbeccen"]) else 0.0
        )
        true_anomaly = float(rng.uniform(0, 2 * np.pi))

        print(f"  Adding {name}: a={semi_major:.4f} AU, m={mass:.6e} Msun, e={eccentricity:.3f}")
        try:
            sim.add(m=mass, a=semi_major, e=eccentricity, inc=inclination, f=true_anomaly)
        except Exception as error:  # noqa: BLE001 - REBOUND raises a variety of types
            print(f"    Warning: could not add {name}: {error}")

    sim.move_to_com()
    return sim, system_planets


def run_and_save(sim, system_name: str, duration_years: float = 20.0, timestep: float = 0.01):
    """Integrate the system and store the trajectory, including the value of G used."""
    n_steps = int(duration_years / timestep)
    times = np.linspace(0, duration_years, n_steps)
    n_bodies = sim.N

    positions = np.zeros((n_steps, n_bodies, 3))
    velocities = np.zeros((n_steps, n_bodies, 3))

    for i, t in enumerate(times):
        sim.integrate(t)
        for j, particle in enumerate(sim.particles):
            positions[i, j] = [particle.x, particle.y, particle.z]
            velocities[i, j] = [particle.vx, particle.vy, particle.vz]

    masses = np.array([particle.m for particle in sim.particles])
    names = [f"{system_name}_star"] + [f"{system_name}_p{k}" for k in range(1, n_bodies)]
    clean_name = system_name.lower().replace(" ", "_").replace("-", "_")
    save_path = simulated_dir() / f"{clean_name}_trajectory.npz"

    np.savez(
        save_path,
        times=times,
        positions=positions,
        velocities=velocities,
        masses=masses,
        names=names,
        G=sim.G,
    )
    print(f"Saved trajectory to {save_path} (G={sim.G:.6f} recorded)")
    return save_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build REBOUND trajectories for known systems.")
    parser.add_argument(
        "--systems", nargs="+", default=TARGET_SYSTEMS, help="system names to generate"
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for the orbital phases")
    parser.add_argument("--years", type=float, default=20.0, help="integration duration")
    args = parser.parse_args(argv)

    csv_path = simulated_dir().parent / "raw" / "exoplanets_raw.csv"
    if not csv_path.exists():
        print(f"{csv_path} not found - run scripts/fetch_nasa_exoplanets.py first")
        return 1

    df = pd.read_csv(csv_path)
    simulated_dir().mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    written = 0
    for name in args.systems:
        sim, _ = setup_system_simulation(name, df, rng)
        if sim is not None and sim.N > 1:
            run_and_save(sim, name, duration_years=args.years)
            written += 1
    print(f"\n{written} trajectories written to {simulated_dir()}")
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
