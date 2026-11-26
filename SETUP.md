# Setting Up Python for EECE 576N

This guide sets up a reproducible Python 3.12 environment for the homework in this
course. It uses [uv](https://docs.astral.sh/uv/), a fast Python package and environment
manager. You only need to do this once; after that, every assignment runs in the same
environment.

The environment is defined by two files in the repository root:

- `pyproject.toml` — lists the direct dependencies (`numpy`, `matplotlib`, `jupyterlab`)
- `uv.lock` — pins the exact version of every package so everyone gets identical results

Do **not** edit or delete `uv.lock`; it is what keeps the environment reproducible.

---

## 1. Install uv

**macOS / Linux**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Homebrew (macOS alternative)**

```bash
brew install uv
```

Then open a new terminal and verify:

```bash
uv --version
```

If you get `command not found`, restart your terminal so the install location is on your
`PATH`.

---

## 2. Get the course repository

```bash
git clone https://github.com/cyrusneary/UBC_EECE_576N_fall_2026.git
cd UBC_EECE_576N_fall_2026
```

If you don't have Git, you can also download the repository as a ZIP from GitHub and
unzip it. (If the repository is private, make sure you have been granted access.)

---

## 3. Create the environment

From the repository root, run:

```bash
uv sync
```

That single command:

1. Downloads a managed Python 3.12 if you don't already have it,
2. Creates a virtual environment in `.venv/`, and
3. Installs the exact pinned packages from `uv.lock`.

Verify everything is working:

```bash
uv run python -c "import numpy, matplotlib, jupyterlab; print('Environment OK')"
```

---

## 4. Running code

You have two equivalent options. Pick whichever you prefer.

### Option A — prefix commands with `uv run` (recommended)

No activation step. `uv run` automatically uses the project environment.

```bash
# Run a homework script
uv run python homework_starter_code/HW1/gridworld_code.py

# Launch Jupyter Lab
uv run jupyter lab
```

### Option B — activate the virtual environment manually

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt)**

```cmd
.venv\Scripts\activate.bat
```

Once activated, your prompt will show `(.venv)` and you can use plain commands:

```bash
python homework_starter_code/HW1/gridworld_code.py
jupyter lab
```

To leave the environment:

```bash
deactivate
```

---

## 5. Adding a package (if you need one)

If an assignment asks you to use an additional library, add it to the project rather than
installing it ad hoc:

```bash
uv add <package-name>
```

This updates `pyproject.toml` and `uv.lock` together so the environment stays
reproducible. Then run your code as usual.

---

## Troubleshooting

**`uv: command not found`**
Restart your terminal. On macOS/Linux the installer adds uv to `~/.local/bin`; on Windows
to `%USERPROFILE%\.local\bin`. Make sure that directory is on your `PATH`.

**PowerShell refuses to run the activation script**
Run PowerShell once with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use
Option A (`uv run`) instead, which needs no activation.

**`uv sync` is slow or fails to download Python 3.12**
This is usually a network/proxy issue. Retry on a stable connection. If your machine
already has Python 3.12 installed, uv will use it instead of downloading.

**Plots don't appear when running a script**
The HW1 script calls `plt.show()`. If nothing pops up, make sure you are running it
interactively (not through a headless/remote session). In Jupyter, plots display inline
automatically.

**`ImportError: No module named numpy`**
You are likely using a different Python than the project environment. Use `uv run python ...`
or make sure the `(.venv)` prompt is visible before running `python`.

**Should I commit `.venv/`?**
No. It is machine-specific and already listed in `.gitignore`. Only `pyproject.toml` and
`uv.lock` are shared.

---

## What's in the environment

| Package     | Purpose                                          |
|-------------|--------------------------------------------------|
| Python 3.12 | Language runtime (managed automatically by uv)   |
| numpy       | Arrays and numerical linear algebra              |
| matplotlib  | Plots and the gridworld visualizations           |
| jupyterlab  | Notebook environment for interactive work        |

Exact versions are recorded in `uv.lock`.
