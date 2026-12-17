
# Number Entanglement

This repository computes distributions of number entanglement for bipartite
systems and saves diagnostic plots.

**Requirements**
- Python 3.8 or newer
- See `requirements.txt` for required packages

**Setup (Windows PowerShell)**
1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

**Run**
From the project root (where `number_entanglement.py` lives) run:

```powershell
python number_entanglement.py <options> <suboptions>
```

This will generate PNG files in the current directory. Filenames include a
suffix determined by the script options (e.g. `_qubits`, `_add`). The histogram
files are named like `hist_chi_D_<dim><suffix>` and summary plots are
`chi_k<suffix>`, `chi_std<suffix>`.

The code contained in `unit_test.py` is used to insure the code behaves correctly, so it
should not be needed by the end user.

The different values for <options> are:
	- "asymmetry": To run the asymmetry calculations. This option has the following sub-
	option:
		- charge_sector: int representing the size of the different charge sectors.
	- "number_entanglement": To run the number entanglement calculations. This option 
	has the following sub-options:
		- qubits: bool representing if we are operating on qubits.
		- add: bool representing if we want to do an addition or a direct matrix 
		multiplication to construct the operators.

