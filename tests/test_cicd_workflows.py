"""
GitHub Actions CI/CD 流水线与工程配置专项单元测试：
  1. 校验 .github/workflows/ci-cd.yml YAML 合法性、触发分支/Tag 与并发策略；
  2. 校验最小权限原则（顶层只读 contents: read，仅 docker-cd 拥有 packages: write）；
  3. 校验门禁依赖（docker-cd 必须等待 backend-ci 与 frontend-ci 全绿，且 PR 不推送镜像）；
  4. 校验 Ruff 高危阻断 + 非阻断告警双步策略与 pytest / pnpm 构建步骤；
  5. 校验 requirements-dev.txt、pyproject.toml 与 frontend/pnpm-workspace.yaml 一致性。
"""
from __future__ import annotations

import pathlib
import tomllib
import yaml


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci-cd.yml"
DEV_REQS_PATH = REPO_ROOT / "requirements-dev.txt"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
PNPM_WS_PATH = REPO_ROOT / "frontend" / "pnpm-workspace.yaml"


def _load_workflow() -> dict:
    assert WORKFLOW_PATH.exists(), "缺少 .github/workflows/ci-cd.yml"
    raw = WORKFLOW_PATH.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    assert isinstance(data, dict)
    return data


def test_cicd_workflow_triggers_and_least_privilege_permissions():
    wf = _load_workflow()
    # PyYAML 1.1 会把裸 `on:` 解析为布尔键 True
    triggers = wf.get("on") if "on" in wf else wf.get(True)
    assert isinstance(triggers, dict)
    assert "push" in triggers
    assert "pull_request" in triggers
    assert "workflow_dispatch" in triggers

    push_branches = triggers["push"]["branches"]
    assert "main" in push_branches
    assert "integrate_langgraph_orchestration" in push_branches
    assert "v*" in triggers["push"]["tags"]

    # 顶层默认最小权限：仅 contents: read
    assert wf.get("permissions") == {"contents": "read"}

    # 并发去重仅取消 PR，避免中途打断正式分支/Tag 镜像发布
    concurrency = wf.get("concurrency", {})
    assert "github.workflow" in str(concurrency.get("group", ""))
    assert "pull_request" in str(concurrency.get("cancel-in-progress", ""))


def test_cicd_jobs_dependencies_ruff_gate_and_ghcr_safety():
    wf = _load_workflow()
    jobs = wf.get("jobs", {})
    assert {"backend-ci", "frontend-ci", "docker-cd"}.issubset(jobs.keys())

    # 1. Backend CI：Ruff 高危阻断 + 全量非阻断报告 + 全量 pytest
    backend_steps = jobs["backend-ci"]["steps"]
    ruff_steps = [s for s in backend_steps if str(s.get("uses", "")).startswith("astral-sh/ruff-action@")]
    assert len(ruff_steps) == 2
    blocking_ruff, advisory_ruff = ruff_steps
    assert "E9,F63,F7,F82" in str(blocking_ruff.get("with", {}).get("args", ""))
    assert not blocking_ruff.get("continue-on-error", False)
    assert advisory_ruff.get("continue-on-error") is True

    run_cmds = "\n".join(str(s.get("run", "")) for s in backend_steps)
    assert "requirements.txt" in run_cmds
    assert "requirements-dev.txt" in run_cmds
    assert "pytest -v tests/" in run_cmds

    # 2. Frontend CI：pnpm 锁文件安装 + build 校验
    frontend_steps = jobs["frontend-ci"]["steps"]
    fe_runs = "\n".join(str(s.get("run", "")) for s in frontend_steps)
    assert "pnpm install --frozen-lockfile" in fe_runs
    assert "pnpm run build" in fe_runs
    node_step = next(s for s in frontend_steps if str(s.get("uses", "")).startswith("actions/setup-node@"))
    assert node_step["with"]["cache"] == "pnpm"
    assert node_step["with"]["cache-dependency-path"] == "frontend/pnpm-lock.yaml"

    # 3. Docker CD：必须依赖前两项 CI，仅在非 PR 时登录并推送 GHCR
    docker_job = jobs["docker-cd"]
    assert set(docker_job["needs"]) == {"backend-ci", "frontend-ci"}
    assert docker_job["permissions"] == {"contents": "read", "packages": "write"}

    docker_steps = docker_job["steps"]
    login_step = next(s for s in docker_steps if str(s.get("uses", "")).startswith("docker/login-action@"))
    assert "pull_request" in str(login_step.get("if", ""))
    assert login_step["with"]["registry"] == "ghcr.io"

    push_step = next(s for s in docker_steps if str(s.get("uses", "")).startswith("docker/build-push-action@"))
    assert push_step["with"]["target"] == "production"
    assert "pull_request" in str(push_step["with"]["push"])
    assert push_step["with"]["cache-from"] == "type=gha"


def test_dev_tooling_config_files_valid():
    assert DEV_REQS_PATH.exists()
    dev_reqs = DEV_REQS_PATH.read_text(encoding="utf-8").lower()
    assert "pytest" in dev_reqs
    assert "pyyaml" in dev_reqs

    assert PYPROJECT_PATH.exists()
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    assert pyproject["tool"]["ruff"]["target-version"] == "py312"
    assert "tests" in pyproject["tool"]["pytest"]["ini_options"]["testpaths"]

    assert PNPM_WS_PATH.exists()
    pnpm_ws = yaml.safe_load(PNPM_WS_PATH.read_text(encoding="utf-8"))
    assert pnpm_ws["allowBuilds"]["esbuild"] is True
