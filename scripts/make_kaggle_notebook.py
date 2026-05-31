from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "kaggle_full_pipeline.ipynb"

FILES = [
    "src/__init__.py",
    "src/candidates.py",
    "src/config.py",
    "src/data.py",
    "src/eda.py",
    "src/features.py",
    "src/infer.py",
    "src/train_ranker.py",
    "src/utils.py",
    "src/validation.py",
    "configs/config_kaggle.yaml",
    "requirements_kaggle.txt",
]


def build_payload() -> str:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in FILES:
            zf.write(ROOT / rel, rel)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def markdown_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def main() -> None:
    payload = build_payload()
    notebook = {
        "cells": [
            markdown_cell(
                "# HSE RecSys HW4 Kaggle Full Pipeline\n\n"
                "Attach the competition data `hse-26-rec-sys-course-competition` to this Kaggle Notebook. "
                "The notebook materializes the project code into `/kaggle/working/hw4_project`, reads data from "
                "`/kaggle/input/hse-26-rec-sys-course-competition`, and writes `/kaggle/working/submission.csv`."
            ),
            code_cell(
                "import os\n"
                "import pathlib\n"
                "import subprocess\n"
                "import sys\n\n"
                "PROJECT_DIR = pathlib.Path('/kaggle/working/hw4_project')\n"
                "CONFIG = PROJECT_DIR / 'configs/config_kaggle.yaml'\n"
                "EXPECTED_COMPETITION_INPUT = pathlib.Path('/kaggle/input/hse-26-rec-sys-course-competition')\n"
                "REQUIRED_FILE_OPTIONS = {\n"
                "    'train': ['train.pq', 'train.pd'],\n"
                "    'items': ['items.pq'],\n"
                "    'test_users': ['test_users.csv'],\n"
                "    'sample_submission': ['sample_submission.csv'],\n"
                "}\n\n"
                "# EDA is useful, but it costs time. Enable it for diagnostics, not for every submit run.\n"
                "RUN_EDA = False\n"
                "# Full validation is memory-heavy on Kaggle. Keep it off for submission runs.\n"
                "RUN_VALIDATION = False\n"
                "TRAIN_FINAL = True\n"
                "RUN_INFERENCE = True\n\n"
                "# Set to False for an emergency low-memory candidate-source baseline.\n"
                "USE_RANKER_FOR_INFERENCE = True\n\n"
                "# Kaggle usually has the needed CPU stack preinstalled. Turn this on only if imports fail and internet is enabled.\n"
                "INSTALL_MISSING = False\n"
                "# implicit is optional; with internet off it is usually unavailable. Keep False for a robust Kaggle run.\n"
                "USE_ALS = False\n"
            ),
            code_cell(
                "import base64\n"
                "import io\n"
                "import shutil\n"
                "import zipfile\n\n"
                f"PAYLOAD_B64 = '{payload}'\n\n"
                "if PROJECT_DIR.exists():\n"
                "    shutil.rmtree(PROJECT_DIR)\n"
                "PROJECT_DIR.mkdir(parents=True, exist_ok=True)\n\n"
                "payload = base64.b64decode(PAYLOAD_B64.encode('ascii'))\n"
                "with zipfile.ZipFile(io.BytesIO(payload)) as zf:\n"
                "    zf.extractall(PROJECT_DIR)\n\n"
                "os.chdir(PROJECT_DIR)\n"
                "print('Project materialized at:', PROJECT_DIR)\n"
                "print('Project files:', sorted(str(p.relative_to(PROJECT_DIR)) for p in PROJECT_DIR.rglob('*') if p.is_file())[:20])\n"
            ),
            code_cell(
                "def resolve_competition_files(folder):\n"
                "    resolved = {}\n"
                "    for key, options in REQUIRED_FILE_OPTIONS.items():\n"
                "        for name in options:\n"
                "            candidate = folder / name\n"
                "            if candidate.exists():\n"
                "                resolved[key] = candidate\n"
                "                break\n"
                "        else:\n"
                "            return None\n"
                "    return resolved\n\n"
                "def find_competition_input():\n"
                "    input_root = pathlib.Path('/kaggle/input')\n"
                "    preferred = [\n"
                "        EXPECTED_COMPETITION_INPUT,\n"
                "        input_root / 'competitions',\n"
                "    ]\n"
                "    for candidate in preferred:\n"
                "        if candidate.exists():\n"
                "            files = resolve_competition_files(candidate)\n"
                "            if files is not None:\n"
                "                return candidate, files\n"
                "    for candidate in sorted(input_root.rglob('*')):\n"
                "        if candidate.is_dir():\n"
                "            files = resolve_competition_files(candidate)\n"
                "            if files is not None:\n"
                "                return candidate, files\n"
                "    print('Available /kaggle/input tree:')\n"
                "    for p in sorted(input_root.rglob('*')):\n"
                "        print(' -', p)\n"
                "    raise FileNotFoundError('Could not find a folder containing competition files: ' + str(REQUIRED_FILE_OPTIONS))\n\n"
                "COMPETITION_INPUT, COMPETITION_FILES = find_competition_input()\n"
                "print('Competition input OK:', COMPETITION_INPUT)\n"
                "print('Competition files:', {k: str(v) for k, v in COMPETITION_FILES.items()})\n"
            ),
            code_cell(
                "mods = ['numpy', 'pandas', 'pyarrow', 'scipy', 'lightgbm', 'yaml', 'tqdm']\n"
                "missing = []\n"
                "for mod in mods:\n"
                "    try:\n"
                "        __import__(mod)\n"
                "        print(mod, 'OK')\n"
                "    except Exception as exc:\n"
                "        print(mod, 'MISSING', exc)\n"
                "        missing.append(mod)\n\n"
                "if missing and INSTALL_MISSING:\n"
                "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements_kaggle.txt'], check=True)\n"
                "elif missing:\n"
                "    raise RuntimeError(f'Missing packages: {missing}. Enable INSTALL_MISSING if Kaggle internet is on.')\n\n"
                "if USE_ALS:\n"
                "    try:\n"
                "        import implicit\n"
                "        print('implicit OK')\n"
                "    except Exception:\n"
                "        if INSTALL_MISSING:\n"
                "            subprocess.run([sys.executable, '-m', 'pip', 'install', 'implicit'], check=True)\n"
                "        else:\n"
                "            raise RuntimeError('USE_ALS=True but implicit is unavailable. Set USE_ALS=False or enable INSTALL_MISSING.')\n"
            ),
            code_cell(
                "import yaml\n\n"
                "with open(CONFIG, 'r', encoding='utf-8') as f:\n"
                "    cfg = yaml.safe_load(f)\n"
                "cfg['paths']['train'] = str(COMPETITION_FILES['train'])\n"
                "cfg['paths']['items'] = str(COMPETITION_FILES['items'])\n"
                "cfg['paths']['test_users'] = str(COMPETITION_FILES['test_users'])\n"
                "cfg['paths']['sample_submission'] = str(COMPETITION_FILES['sample_submission'])\n"
                "cfg['candidates']['als_enabled'] = bool(USE_ALS)\n"
                "with open(CONFIG, 'w', encoding='utf-8') as f:\n"
                "    yaml.safe_dump(cfg, f, sort_keys=False)\n"
                "print('Using config:', CONFIG)\n"
                "print('ALS enabled:', cfg['candidates']['als_enabled'])\n"
                "print('Submission path:', cfg['paths']['submission'])\n"
            ),
            code_cell(
                "def run(cmd):\n"
                "    print('\\n$ ' + ' '.join(map(str, cmd)))\n"
                "    subprocess.run(list(map(str, cmd)), check=True)\n\n"
                "if RUN_EDA:\n"
                "    run([sys.executable, '-m', 'src.eda', '--config', CONFIG])\n"
                "if RUN_VALIDATION:\n"
                "    run([sys.executable, '-m', 'src.train_ranker', '--config', CONFIG, '--mode', 'validate'])\n"
                "if TRAIN_FINAL:\n"
                "    run([sys.executable, '-m', 'src.train_ranker', '--config', CONFIG, '--mode', 'final'])\n"
                "if RUN_INFERENCE:\n"
                "    infer_cmd = [sys.executable, '-m', 'src.infer', '--config', CONFIG, '--output', '/kaggle/working/submission.csv']\n"
                "    if not USE_RANKER_FOR_INFERENCE:\n"
                "        infer_cmd.append('--no-ranker')\n"
                "    run(infer_cmd)\n"
            ),
            code_cell(
                "import json\n"
                "import pandas as pd\n\n"
                "submission = pathlib.Path('/kaggle/working/submission.csv')\n"
                "if not submission.exists():\n"
                "    raise FileNotFoundError('/kaggle/working/submission.csv was not created')\n"
                "sub = pd.read_csv(submission)\n"
                "print(sub.head())\n"
                "print('rows:', len(sub))\n"
                "print('users:', sub['user_id'].nunique())\n"
                "print('min/max rows per user:', sub.groupby('user_id').size().min(), sub.groupby('user_id').size().max())\n\n"
                "metrics_path = pathlib.Path('/kaggle/working/artifacts/validation_metrics.json')\n"
                "if metrics_path.exists():\n"
                "    print(json.dumps(json.loads(metrics_path.read_text()), indent=2))\n"
            ),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
