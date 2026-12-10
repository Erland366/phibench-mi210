"""The solver pipeline's scripts (scripts/solver/): they parse, take their folders and lock from the named roots and
K2_GPU_LOCK, use the pool's GPUs, and the recorded anchors are the medians of their recorded runs."""
import json
import os
import statistics
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SOLVER = REPO / 'scripts' / 'solver'


def bash(script: str, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run(['bash', '-c', script], capture_output=True, text=True, env={**os.environ, **env}, cwd=REPO)


@pytest.fixture
def work(tmp_path):
    f = tmp_path / 'roots.json'
    f.write_text(json.dumps({'WORK': str(tmp_path / 'work'), 'SCRATCH': str(tmp_path / 'scratch')}))
    return {'PHIBENCH_ROOTS': str(f), 'WORK_DIR': str(tmp_path / 'work'), 'SCRATCH_DIR': str(tmp_path / 'scratch')}


@pytest.mark.parametrize('script', sorted(p.name for p in SOLVER.glob('*.sh')))
def test_every_script_parses(script):
    subprocess.run(['bash', '-n', str(SOLVER / script)], check=True)


def test_no_script_names_a_lock_file_or_a_gpu_list():
    for p in SOLVER.glob('*.sh'):
        text = p.read_text()
        assert '.lock' not in text, f'{p.name}: the lock comes from K2_GPU_LOCK'
        assert '4,5,6,7' not in text, f'{p.name}: GPUs come from the pool (HIP_VISIBLE_DEVICES)'


def test_lib_takes_its_folders_from_the_named_roots(work):
    env = {k: v for k, v in os.environ.items() if not k.startswith('APPTAINER_')}
    out = subprocess.run(['bash', '-c', f'source {SOLVER}/lib.sh; echo "$SOLVER_HOME|$AGENTS|$APPTAINER_TMPDIR|$APPTAINER_CACHEDIR"'],
                         capture_output=True, text=True, env={**env, **work}, cwd=REPO)
    assert out.returncode == 0, out.stderr
    w, s = work['WORK_DIR'], work['SCRATCH_DIR']
    assert out.stdout.strip() == f'{w}/phibench-apptainer|{w}/agents|{s}/apptainer-tmp|{s}/apptainer-cache'


def test_no_script_writes_large_files_to_tmp():
    # the root disk can be small (303: 60 GB free); sandboxes and Apptainer's files go to $SCRATCH
    for p in SOLVER.glob('*.sh'):
        for line in p.read_text().splitlines():
            if '/tmp/' in line and not line.lstrip().startswith('#'):
                assert 'mktemp' in line, f'{p.name}: {line.strip()}'


def test_lib_refuses_a_machine_without_work(tmp_path):
    f = tmp_path / 'roots.json'
    f.write_text(json.dumps({'RESULTS': '/r'}))
    out = bash(f'source {SOLVER}/lib.sh; echo reached', {'PHIBENCH_ROOTS': str(f)})
    assert out.returncode != 0 and 'reached' not in out.stdout and 'WORK' in out.stderr


def test_timing_scripts_refuse_without_a_lock(work):
    env = {k: v for k, v in work.items()}
    out = subprocess.run(['bash', str(SOLVER / 'final_score.sh'), 'x', 'y', '-1'], capture_output=True, text=True,
                         env={**{k: v for k, v in os.environ.items() if k != 'K2_GPU_LOCK'}, **env}, cwd=REPO)
    assert out.returncode == 1 and 'K2_GPU_LOCK is not set' in out.stderr


def test_a_held_lock_is_an_error_not_a_wait(work, tmp_path):
    lock = tmp_path / 'gpus.lock'
    script = (f'exec 9>{lock}; flock -x 9; '
              f'K2_GPU_LOCK={lock} bash {SOLVER}/calibrate_cpu.sh sif task out')
    out = bash(script, work)
    assert out.returncode == 75 and 'held by another job' in out.stderr


def test_server_needs_the_pool_gpus(work):
    out = subprocess.run(['bash', str(SOLVER / 'serve_qwen.sh'), 'run'], capture_output=True, text=True, cwd=REPO,
                         env={**{k: v for k, v in os.environ.items() if k != 'HIP_VISIBLE_DEVICES'}, **work})
    assert out.returncode != 0 and 'HIP_VISIBLE_DEVICES' in out.stderr


def test_recorded_anchor_is_the_median_of_its_runs():
    rec = json.loads((SOLVER / 'local-anchors.json').read_text())
    for name, t in rec['tasks'].items():
        assert len(t['oracle_speedups']) == 5, name
        assert statistics.median(t['oracle_speedups']) == t['anchor'], name
        assert (REPO / t['plan']).is_file(), name


def test_qwen_code_lock_pins_the_version_the_runs_used():
    lock = json.loads((SOLVER / 'qwen-code' / 'package-lock.json').read_text())
    assert lock['packages']['node_modules/@qwen-code/qwen-code']['version'] == '0.28.4'
