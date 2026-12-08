PRISM v2 — Wireless digital twin simulation
A wireless digital twin keeps a record of conditions across a network. When devices move or local conditions change, part of that record can become outdated. If the network can refresh only a limited number of cells at each step, which cells should it update first?

[Open the simulation notebook](prism_gpu_v2.ipynb). It compares PRISM, which uses predicted device movement to prioritize updates, with five alternatives. The experiments measure how accurately the twin represents conditions at device locations, how often decisions succeed, and how much sensing they require.
Quick start
1. Put the notebook in a writable project folder and open a terminal there. Use Python 3.10 or newer.
2. Install the packages in the Python environment you will use as the notebook kernel.
   python -m pip install jupyterlab ipykernel torch numpy scipy matplotlib
   For NVIDIA GPU acceleration, install a CUDA-enabled PyTorch build compatible with your system. The setup cell reports the selected device. The notebook also runs on CPU.
3. Open the notebook in JupyterLab with the command below, or open it in VS Code with the Python and Jupyter extensions. Select the same Python environment.
   jupyter lab prism_gpu_v2.ipynb
4. Keep QUICK_TEST = True and run all cells in order. The final cell prints the location of the results archive. The notebook generates its own simulation data and Python modules.
Simulation setup
Setting	Default in the paper scenario
Network area	1,500 m × 1,500 m, divided into 15 × 15 cells
Devices	100 devices with random-waypoint mobility at 8 m/s
Duration	300 steps of 1 second each
Refresh budget	30 cells per step for budgeted policies
Periodic comparison	Full synchronization every 8 steps
Traffic slices	URLLC, eMBB and mMTC


The paper scenario uses the manuscript's network settings. The extended scenario adds stationary mMTC devices and varies the event rate across cells while keeping the same mean. Decisions arise when a device crosses a cell boundary or an event affects an occupied cell. Under the v2 rules, a policy can request a fresh observation before acting if the slice deadline allows it. This check adds sensing overhead and latency.
What the notebook compares
PRISM is compared with periodic full synchronization, fixed-radius predictive updates, uncertainty-first updates based on age of information (AoI), closed-loop reactive updates, and decision-aware value of information (VoI). Policies evaluated with the same seed see the same devices and events, which allows a paired comparison.
Notebook guide
Section	What it does
0. Setup	Checks dependencies, selects GPU or CPU, and sets the scenarios and seed count.
1. Code modules	Writes the simulator (prism_sim.py), experiment driver (experiments.py) and plotting code (figs.py) into the working folder. Rerunning these cells overwrites those files, so make lasting edits in the notebook.
2. Table II check	Runs the original policy rules as a check against the submitted results. The PyTorch and original NumPy versions use different random streams, so individual results can differ.
3. Experiments	Runs policy comparisons and sweeps, then saves per-seed results.
4. Figures and tables	Reads saved results, generates plots and tables, and previews the paper-scenario plots.
5. Export	Bundles the results, figures and three generated modules into a ZIP archive.


Choosing a run
Edit the settings in section 0 before running the experiments.
Setting	How to use it
QUICK_TEST	True uses 10 seeds per standard sweep point. False uses 500. The learning experiment uses at most 100, and the separate Table II check uses its own seed counts.
SCENARIOS	The default runs both scenarios. Use ("paper",) to run only the paper settings.
ONLY	None runs all experiments. To update just the budget sweep, use ["budget"]. The legacy comparison also runs.




