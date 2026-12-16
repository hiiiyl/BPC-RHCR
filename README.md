# BPC-RHCR

Code and results for **Predicting Task Completion for Lifelong UAV Fleet Coordination under Delayed Feedback**.

BPC-RHCR estimates travel to service regions under delayed feedback, predicts task completions after tracking and conflict resolution, and screens swept trajectories. In the 1,000-step grid experiments it completed 0.8911 tasks per step with 0.483% unsafe steps. The corresponding RCSR-RHCR averages were 0.8395 and 1.211%.

## Check the paper results

Use Python 3.10 in a clean environment. All paths below are relative to this repository.

```sh
python -m pip install -r requirements.txt
python verify.py
python figures.py
```

The verification script checks the six-planner means, paired inputs and component comparisons, then recomputes the release experiments' paired estimates and bootstrap intervals from the episode tables. The plotting script writes Figures 3 and 4 in results/. Times New Roman must be installed to match the typeset figures.

## Replay simulations

The simulator and the state reconstruction baseline come from the pinned RCSR-RHCR revision. Its source files are checked against the experiment manifests. Preserve LF line endings.

```sh
git -c core.autocrlf=false clone https://github.com/hiiiyl/RCSR-RHCR.git upstream
git -C upstream checkout 046e98c34411e0ff864ccdfa29079e79ceafe3e8
python replay.py main-short 1
python replay.py main-long 1
python replay.py fair 1
python replay.py matched 1
python replay.py ablation 1
python replay.py mismatch 1
```

The second argument is a zero-based episode index. Main rows follow results/main/episodes.csv filtered by horizon. Other panels use original_episodes.csv followed by additional_episodes.csv. The replay regenerates the random inputs from seed, fleet and horizon and compares their digest, throughput, contacts and closed near misses with the archived row. First runs include Numba compilation.

The main implementation is in [service_prefix_controller.py](experiments/main/src/bpc_rhcr/service_prefix_controller.py) and [paired_allocator.py](experiments/main/src/bpc_rhcr/integrations/paired_allocator.py). The experiments directory keeps the runner and controller revision used by each protocol together. Run each protocol in a separate Python process. The external adapter implements the four additional comparison policies.

## Results by experiment

| Paper comparison | Records | Policy identifiers |
| --- | --- | --- |
| Figures 3 and 4 | [Main](results/main) | SP-Gated denotes BPC-RHCR and RCSR denotes RCSR-RHCR |
| Table 1 | [120 steps](results/fair), [240 steps](results/matched) | A is RCSR, B is the guarded baseline, C is BPC-RHCR |
| Component removal and speed mismatch | [Ablation](results/ablation), [Mismatch](results/mismatch) | Use combined estimates across seed clusters |
| Table 2 and sensitivity | [Release](results/release) | Gate is BPC-RHCR, Direct uses expected-distance matching without paired acceptance |
| Physical arrival at grid completion | [Arrival counts](results/arrival.csv) | end_both counts physical presence at the end of a grid completion step |

Throughput is measured in tasks per fleet step. Exposure is expressed in percent and differences in percentage points. The grid and body panels apply distinct task release criteria. Timing measurements depend on the host.

To regenerate the release experiments, run these scripts in order after setting up the simulator. They use multiple worker processes and save their own command histories locally. The repository includes episode-level measurements and summary tables. Generated traces and compilation caches are excluded.

```sh
python experiments/release/panel.py
python experiments/release/extend_matched.py
python experiments/release/sensitivity.py
python experiments/release/analyse.py
```

The last command writes episodes.csv and effects.csv under experiments/release/ for comparison with results/release/.
