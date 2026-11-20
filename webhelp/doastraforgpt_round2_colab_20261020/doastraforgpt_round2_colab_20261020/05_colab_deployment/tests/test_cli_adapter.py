"""Scope isolation and upstream false-zero remote execution regression."""
import importlib.util
import json
from pathlib import Path
from types import ModuleType,SimpleNamespace
import sys
import pytest

BASE=Path(__file__).resolve().parents[1]


def adapter():
    spec=importlib.util.spec_from_file_location("cli_adapter_fixture",BASE/"cli/entry.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_other_session_or_runtime_control_is_rejected():
    cli=adapter()
    cli.check_scope(["exec","-s",cli.SESSION,"-f","owned.py"])
    for args in (["exec","-s","doastra-cli-env-20261020"], ["new"], ["stop","-s",cli.SESSION],
                 ["exec"], ["restart-kernel","-s",cli.SESSION]):
        with pytest.raises(SystemExit):cli.check_scope(args)


@pytest.mark.parametrize("new_error",[False,True])
def test_remote_error_is_not_hidden_by_upstream_success(tmp_path,monkeypatch,new_error):
    cli=adapter();cli.PRIVATE=tmp_path
    history=tmp_path/"history"/(cli.SESSION+".jsonl");history.parent.mkdir()
    history.write_text(json.dumps(dict(outputs=[dict(output_type="error",evalue="old failure")]))+"\n")
    session=SimpleNamespace(endpoint=cli.ENDPOINT)
    monkeypatch.setattr(cli,"configure",lambda:SimpleNamespace(get_session=lambda name:session,store=SimpleNamespace(add=lambda value:None)))
    parent=ModuleType("colab_cli");upstream=ModuleType("colab_cli.cli")
    def main():
        with history.open("a") as out:
            output=dict(output_type="error",evalue="new remote failure") if new_error else dict(output_type="stream",text="PASS")
            out.write(json.dumps(dict(outputs=[output]))+"\n")
        raise SystemExit(0)
    upstream.main=main;parent.cli=upstream
    monkeypatch.setitem(sys.modules,"colab_cli",parent)
    monkeypatch.setitem(sys.modules,"colab_cli.cli",upstream)
    monkeypatch.setattr(sys,"argv",["fixture","exec","-s",cli.SESSION,"-f","owned.py"])
    if new_error:
        with pytest.raises(SystemExit,match="Remote execution returned an error"):cli.main()
    else:cli.main()


@pytest.mark.parametrize("active_owner",[False,True])
def test_release_targets_only_owned_completed_vm_and_refuses_live_owner(tmp_path,monkeypatch,active_owner):
    cli=adapter();cli.BASE=tmp_path;(tmp_path/"observations").mkdir()
    parent=ModuleType("colab_cli");contents=ModuleType("colab_cli.contents")
    def request(*a,**kw):
        if active_owner:return {}
        raise FileNotFoundError()
    contents.ContentsClient=lambda s:SimpleNamespace(_request=request)
    monkeypatch.setitem(sys.modules,"colab_cli",parent)
    monkeypatch.setitem(sys.modules,"colab_cli.contents",contents)
    monitor=ModuleType("monitor")
    owner=dict(owner_chat="01a158e1-23f9-7570-80d0-b95fceef8c86",endpoint=cli.ENDPOINT,current_run="own-run")
    final=dict(release_allowed=True,summary=dict(actual_optimizer_updates=10000,run="own-run",durability_level="FIXTURE_READBACK"))
    monitor.get_json=lambda c,p:owner if p.endswith("RUNTIME_OWNER.json") else final
    monkeypatch.setitem(sys.modules,"monitor",monitor)
    released=[];removed=[]
    state=SimpleNamespace(get_session=lambda n:SimpleNamespace(endpoint=cli.ENDPOINT),
        client=SimpleNamespace(unassign=lambda endpoint:released.append(endpoint),list_assignments=lambda:[SimpleNamespace(endpoint="OTHER_OWNER_CPU")]),
        store=SimpleNamespace(remove=lambda name:removed.append(name)))
    if active_owner:
        with pytest.raises(RuntimeError,match="owner still exists"):cli.release_completed_training(state)
        assert not released and not removed
    else:
        cli.release_completed_training(state)
        assert released==[cli.ENDPOINT] and removed==[cli.SESSION]
        result=json.loads((tmp_path/"observations/CLI_T4_RELEASE.json").read_text())
        assert result["status"]=="RELEASED_CONFIRMED_BY_SERVER_ASSIGNMENT_INVENTORY"
        assert result["remaining_endpoints"]==["OTHER_OWNER_CPU"]
