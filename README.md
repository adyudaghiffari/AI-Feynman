# SEMF × AI Feynman — WSL Ubuntu Starter Kit

This project adapts the supplied AI-Feynman repository for the locked SEMF × AI Feynman workflow:

- AME2016 is used only for `(A,Z)` availability/membership.
- AME2020 is the sole source of reference binding energies.
- `D_shared = D2016_valid ∩ D2020_valid` is the development dataset.
- `D_new = D2020_valid \ D2016_valid` is held out for external testing.
- Residual is calculated for all `D_shared` first: `R2020 = B_AME2020 - B_SEMF`.
- Then `D_shared` is stratified into approximately 80% training and 20% validation.
- AI Feynman receives **training only**. Candidate scoring is done separately on validation.

The upstream AI-Feynman source is included under `third_party/AI-Feynman/Code` with its MIT license. Its original `run_aifeynman()` wrapper is intentionally not used for this study (see “Important data-leakage note”).

## 1. WSL Ubuntu setup

If WSL/Ubuntu is not installed yet, open **PowerShell as Administrator** and run:

```powershell
wsl --install -d Ubuntu
```

Restart if Windows asks, then launch Ubuntu from the Start menu and create the Linux username/password. Check the distro/version from PowerShell with `wsl -l -v` (the distro should show WSL 2).

Open **Ubuntu in WSL**. Keep the project inside the Linux filesystem (for example `~/projects/...`), not under `/mnt/c`, because Linux tools perform better on the WSL filesystem. Microsoft recommends storing source on the same filesystem as the tools that use it: https://learn.microsoft.com/windows/wsl/setup/environment

If the ZIP was downloaded to Windows Downloads, copy/extract it from WSL (replace `<WindowsUser>` with the Windows profile folder name):

```bash
mkdir -p ~/projects
cd ~/projects
unzip /mnt/c/Users/<WindowsUser>/Downloads/SEMF_AI_Feynman_WSL_Starter.zip
cd SEMF_AI_Feynman_WSL_Starter
```

For a one-command setup, run the helper from the project root:

```bash
bash scripts/setup_wsl_ubuntu.sh
```

It installs Linux build tools, creates `.venv`, installs CPU PyTorch and Python requirements, normalizes shell line endings, compiles the Fortran programs, and checks the environment. If you prefer to inspect each step, use the manual commands below.

Install system dependencies:

```bash
sudo apt update
sudo apt upgrade -y
sudo apt install -y build-essential gfortran tcsh coreutils dos2unix git unzip python3 python3-venv python3-pip
```

Create and activate a virtual environment from the project root:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Install the **CPU-only** PyTorch wheel (appropriate for a Ryzen laptop without an NVIDIA CUDA GPU):

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Then install the remaining Python dependencies:

```bash
python -m pip install -r requirements.txt
```

PyTorch's official installation selector supports Linux + pip + CPU and currently requires Python 3.10 or later: https://pytorch.org/get-started/locally/

## 2. Compile the AI-Feynman Fortran programs

The supplied archive uses Windows CRLF line endings in shell scripts. Normalize them before running:

```bash
cd third_party/AI-Feynman/Code
dos2unix compile.sh *.scr
chmod +x compile.sh *.scr
bash compile.sh
cd ../../../
```

Check the environment:

```bash
python scripts/check_environment.py
```

If `csh` is not found after installing `tcsh`, check `command -v tcsh` and `ls -l /bin/csh`. The upstream scripts use the `/bin/csh` shebang.

## 3. Prepare the AME tables

This starter kit deliberately does not guess the raw AME file layout. First convert the filtered AME tables to these normalized CSV formats:

`data/raw/ame2016_valid.csv`:

```csv
A,Z
56,26
58,28
```

`data/raw/ame2020_valid.csv`:

```csv
A,Z,B_AME2020_MeV
56,26,492.253
58,28,506.456
```

The numbers above are illustrative only, not research data. Apply the study's filters **before** running the scripts: ground state only; exclude isomer/excited states and TMS/estimated entries (including `#`); one row per `(A,Z)`; record uncertainties without applying an initial hard cut-off.

AME2016 file needs only `A,Z`; its binding-energy values are not read by the pipeline.

Build `D_shared` and `D_new` using identity `(A,Z)`:

```bash
python scripts/prepare_ame_sets.py \
  --ame2016 data/raw/ame2016_valid.csv \
  --ame2020 data/raw/ame2020_valid.csv
```

Outputs:
- `data/processed/D_shared_AME2020.csv`
- `data/processed/D_new_AME2020.csv`
- `data/processed/dataset_summary.json`

## 4. Inspect and split D_shared

Inspect the actual mass and parity distribution first:

```bash
python scripts/inspect_shared_distribution.py
```

Choose internal mass-bin edges **after inspecting these results**. Then build the residual and split it:

```bash
python scripts/build_residual_split.py \
  --mass-edges 80,120,160,200 \
  --seed 42
```

The mass edges shown are placeholders only. Replace them with boundaries justified by the observed `D_shared` distribution. If a combined mass-range/parity stratum has fewer than two rows, the script stops rather than silently switching to an unstratified split; use fewer/coarser mass bins after inspecting the data.

Outputs include:
- `D_shared_residuals_AME2020.csv` — residual calculated for all shared nuclides before splitting.
- `train_residuals.csv` and `validation_residuals.csv`.
- `train_for_aifeynman.txt` — numeric, headerless columns `A Z R2020` for AI Feynman.
- `split_metadata.json` — seed, mass edges, stratum counts, SEMF parameters, and split sizes.

The SEMF implementation uses the locked Chowdhury–Samanta–Basu (2005) coefficients:
`av=15.78`, `as=18.34`, `ac=0.71`, `aa=23.21`, `ap=12.00 MeV`; Coulomb `Z(Z-1)/A^(1/3)`; asymmetry `(A-2Z)^2/A`; pairing `+ap/sqrt(A)` for even-even, `0` for odd-A, and `-ap/sqrt(A)` for odd-odd.

## 5. Run AI Feynman on training only

Start with pilot settings suitable for a CPU laptop:

```bash
python scripts/run_aifeynman_train_only.py \
  --bf-seconds 5 \
  --polyfit-degree 2 \
  --nn-epochs 500 \
  --seed 42
```

This calls the upstream `run_AI_all()` function directly, passing a training-only input file. It does not pass validation or `D_new` to the symbolic-regression engine. Each run gets a unique name under `results/` and a unique input file under the upstream Code folder, avoiding accidental reuse of saved neural-network weights.

The 5-second brute-force limit, polynomial degree 2, and 500 NN epochs are **pilot settings**, not locked scientific hyperparameters. Record and justify the final settings used in the thesis. Do not choose settings by looking at `D_new`.

## 6. Score candidates on validation

Use the candidates file printed by the previous script, for example:

```bash
python scripts/score_validation.py \
  --candidates results/semf_YYYYMMDD_HHMMSS/candidates.csv \
  --validation data/processed/validation_residuals.csv \
  --output results/validation_candidate_scores.csv
```

The validation scorer evaluates each symbolic expression on `(A,Z)` and reports physical-unit RMSE/MAE in MeV against `R2020`. AI-Feynman's internal score is retained separately and must not be mistaken for thesis RMSE/MAE. Candidates with non-finite or complex predictions are marked invalid.

Use validation accuracy together with symbolic complexity and numerical stability to select the final correction. The script sorts for review; it does **not** declare the final equation automatically. Record the selected equation and the reason for selection before any external evaluation.

## 7. Evaluate the frozen correction (only after equation lock)

After you have selected one correction expression using training + validation, save the **single final expression** to a one-line file, e.g. `results/final_correction.txt`. Use the reviewed `A,Z` notation or AI-Feynman's `x0,x1` notation:

```text
0.001*A + 0.002*Z
```

Then run the final evaluator:

```bash
python scripts/evaluate_frozen_model.py \
  --confirm-equation-locked \
  --equation results/final_correction.txt \
  --ame2020-valid data/raw/ame2020_valid.csv \
  --validation data/processed/validation_residuals.csv \
  --new data/processed/D_new_AME2020.csv
```

The script reports Model 1 vs Model 2 for `B`, `Sn`, and `Sp`:

- internal validation: both nuclides in a separation-energy pair must be in validation;
- external main: target must be in `D_new`; neighbor only needs to be valid in the full AME2020 table;
- external robustness: both target and neighbor must be in `D_new`.

It writes `results/final_evaluation/metrics.csv` and metadata. The `--confirm-equation-locked` flag is mandatory to make the point explicit: do not run this external-evaluation step to choose or tune the correction.

## 8. Important data-leakage note

Do **not** call the upstream `run_aifeynman()` wrapper for the thesis split. In the supplied `Code/S_run_aifeynman.py`:

1. its train/test index slices overlap when `test_percentage=20`;
2. after the initial training search, its brute-force-number snapping, expression snapping, and final gradient-descent refinement read the original unsplit dataset; and
3. dimensional analysis is run before that split.

This adapter avoids those paths by calling `run_AI_all()` with the training file as its only input. Validation is handled by `score_validation.py` after candidate generation. `D_new` is never referenced by the training runner.

## 9. Working in VS Code

From the WSL project root:

```bash
code .
```

Install the **WSL** extension in Windows VS Code if prompted. The Python interpreter should be `${workspaceFolder}/.venv/bin/python`.

## 10. Optional WSL memory cap

For an 8 GB Windows laptop, you can optionally cap WSL to leave memory for Windows. Create `%UserProfile%\.wslconfig` in Windows with:

```ini
[wsl2]
memory=5GB
processors=3
swap=4GB
```

Then run `wsl --shutdown` in PowerShell and reopen Ubuntu. This is optional; do not add it if your machine has more RAM or a different workload.

## 11. Expected project tree

```text
SEMF_AI_Feynman_WSL_Starter/
├── data/
│   ├── raw/                  # normalized AME CSV files (not included)
│   └── processed/            # D_shared, D_new, residuals, train, validation
├── results/
├── scripts/
│   ├── prepare_ame_sets.py
│   ├── semf_core.py
│   ├── inspect_shared_distribution.py
│   ├── build_residual_split.py
│   ├── run_aifeynman_train_only.py
│   ├── score_validation.py
│   ├── evaluate_frozen_model.py
│   ├── setup_wsl_ubuntu.sh
│   └── check_environment.py
├── third_party/AI-Feynman/Code/
├── requirements.txt
└── README.md
```

**No real AME data are bundled.** The scripts expect filtered, normalized CSVs so that the raw AME format and filtering decisions remain explicit and auditable.

## 11. Run dengan Jupyter Notebook

Notebook interaktif tersedia di `SEMF_AI_Feynman_Workflow.ipynb`. Setup sebelumnya juga memasang JupyterLab dan ipykernel. Dari project root dan setelah mengaktifkan `.venv`, jalankan:

```bash
source .venv/bin/activate
jupyter lab
```

Buka `SEMF_AI_Feynman_Workflow.ipynb`, lalu pilih kernel `Python 3 (SEMF-AIFeynman)` atau interpreter `.venv/bin/python`. Jalankan cell secara berurutan. Notebook sengaja menghentikan split jika `MASS_EDGES` belum ditentukan setelah inspeksi distribusi; notebook juga mengunci external evaluation sampai persamaan final dikonfirmasi.

Jika ingin memakai VS Code, buka folder project melalui WSL (`code .`), instal ekstensi Python dan Jupyter pada sisi WSL, lalu pilih interpreter `.venv/bin/python`.
