from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "scripts"))

import check_sanitization as cs  # noqa: E402


def test_repository_passes_sanitization_scan() -> None:
    report = cs.scan_repository(PROJECT)
    assert report["files_scanned"] >= 15
    assert report["clean"] is True, f"Sanitization findings: {report['findings']}"
    assert report["finding_count"] == 0


def test_sanitization_scanner_detects_synthetic_leaks(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
    synthetic_path = "/" + "mnt/corp_vol/alice/project"
    synthetic_ip = "172." + "19.8.42:9000"
    synthetic_tok = "sk" + "-abcdefghij1122334455"
    (tmp_path / "bad.py").write_text(
        f'HOST_PATH = "{synthetic_path}"\n'
        f'API_IP = "{synthetic_ip}"\n'
        f'TOKEN = "{synthetic_tok}"\n',
        encoding="utf-8",
    )
    report = cs.scan_repository(tmp_path, extra_terms=["corp_secret_name"])
    assert report["clean"] is False
    rules = {f["rule"] for f in report["findings"]}
    assert "committed_env_file" in rules
    assert "host_path_leak" in rules
    assert "private_ip_leak" in rules
    assert "api_key_literal" in rules


def test_sanitization_cli_exits_zero_on_repo() -> None:
    res = subprocess.run(
        [sys.executable, str(PROJECT / "scripts" / "check_sanitization.py"), "--repo-root", str(PROJECT)],
        capture_output=True,
        text=True,
        check=True,
    )
    doc = json.loads(res.stdout)
    assert doc["clean"] is True
