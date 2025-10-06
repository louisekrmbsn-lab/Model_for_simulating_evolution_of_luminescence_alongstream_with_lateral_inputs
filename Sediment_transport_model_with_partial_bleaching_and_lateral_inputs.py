# -*- coding: utf-8 -*-
"""
Created on Fri Jul 11 09:41:54 2025

@author: louise.karman-besson
"""

import pandas as pd
import numpy as np
from tqdm import tqdm
import os

def run_simulation(lat_input, simul, output_folder="."):
    # ----- Paramètres fixes -----
    Tot_grains_in_the_river = 400
    Proportion_of_sat = 0.5
    riverlength = 200
    concentrationinit1 = 50
    concentration_sat = 500
    DR = 3.55 / 1000
    Mean_dx_km = 0.75
    Mean_Rt = 20
    P = 0.075
    bleach_rate = 0.5
    alpha = 2
    random_seed = 42
    lat_interval_km = 1

    np.random.seed(random_seed)
    tqdm.pandas()

    # ----- Initialisation -----
    N_grains_added_alongstream = int(lat_input * Tot_grains_in_the_river)
    N_grains_in_the_system_atx0 = Tot_grains_in_the_river - N_grains_added_alongstream
    N_unsat = int(N_grains_in_the_system_atx0 * (1 - Proportion_of_sat))
    N_sat_x0 = N_grains_in_the_system_atx0 - N_unsat
    grains = []

    for _ in range(N_unsat):
        grains.append((0.0, concentrationinit1))
    for _ in range(N_sat_x0):
        grains.append((0.0, concentration_sat))

    lat_positions = np.arange(lat_interval_km, riverlength + 1e-6, lat_interval_km)
    if len(lat_positions) == 0:
        raise ValueError("Aucun point d'injection latérale — ajuste les paramètres.")

    grains_per_position = N_grains_added_alongstream // len(lat_positions)
    reste = N_grains_added_alongstream % len(lat_positions)

    for i, xi in enumerate(lat_positions):
        n_grains_here = grains_per_position + (1 if i < reste else 0)
        for _ in range(n_grains_here):
            grains.append((round(xi, 2), concentration_sat))

    # ----- Simulation -----
    records = []
    print(f"\nSimulation {simul} avec lat_input = {lat_input:.2f}")

    for grain_id, (x_init, conc_init) in tqdm(enumerate(grains), total=len(grains), desc="Grains simulés"):
        x, conc, t, step = x_init, conc_init, 0.0, 0
        while x <= riverlength:
            dx = np.random.exponential(Mean_dx_km)
            rest = (np.random.pareto(alpha) + 1 / Mean_Rt) * Mean_Rt
            bleaching = np.random.random() < P
            x += dx
            t += rest
            conc = max(1.0, conc * bleach_rate) if bleaching else conc + DR * rest

            records.append([
                grain_id, step, round(t, 1), alpha, Mean_Rt, Mean_dx_km, P,
                round(x, 2), round(dx, 2), round(conc, 1), bleaching, round(rest, 2),
                bleach_rate, lat_input, N_grains_in_the_system_atx0,
                Tot_grains_in_the_river, riverlength, concentrationinit1,
                concentration_sat, Proportion_of_sat, simul
            ])
            step += 1

    # ----- Export -----
    columns = [
        'GrainNumber','step','t','alpha','Mean_Rt','Mean_dx_km','P','x','dx','concentration',
        'bleaching','resting time','bleach_rate','lat_input','N_grains_in_the_system_atx0',
        'Tot_grains_in_the_river','riverlength','concentrationinit1','concentration_sat',
        'Proportion_of_sat','simul'
    ]
    df = pd.DataFrame.from_records(records, columns=columns)
    filename = f"Output_model_{Tot_grains_in_the_river}Grains_{riverlength}km_alpha{alpha}_Rt{Mean_Rt}_P{P}_dx{Mean_dx_km}_lat{int(lat_input*100)}p_each{lat_interval_km}km_simul{simul}.csv"
    filepath = os.path.join(output_folder, filename)
    df.to_csv(filepath, index=False)
    print(f"✅ Simulation sauvegardée dans : {filepath}")

# ------------------ Lancer plusieurs simulations ------------------
lat_inputs = np.arange(0, 0.04, 0.05)  # [0.5, 0.55, ..., 0.95]

for i, lat in enumerate(lat_inputs, start=1):
    run_simulation(lat_input=round(lat, 2), simul=i)
    

