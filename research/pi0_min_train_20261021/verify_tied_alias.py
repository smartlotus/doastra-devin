"""Regression for the actual single-copy tied-weight header finding; no pi0 model."""
import argparse
from pathlib import Path
import tempfile
import torch
from .core import sha, strict_load, write


def run(output):
    from safetensors.torch import save_file
    output=Path(output)
    with tempfile.TemporaryDirectory(dir=output.parent/"local_assets") as directory:
        root=Path(directory)
        model=torch.nn.Module()
        model.model=torch.nn.Module()
        model.model.embedding=torch.nn.Embedding(3,2)
        model.model.head=torch.nn.Linear(2,3,bias=False)
        model.model.head.weight=model.model.embedding.weight
        weights=root/"one_alias.safetensors"
        expected=torch.arange(6,dtype=torch.float32).reshape(3,2)
        save_file({"head.weight":expected},str(weights))
        receipt=strict_load(model,weights,sha(weights))
        assert receipt["tied_aliases_from_actual_parameter_identity"]=={"model.embedding.weight":"model.head.weight"}
        assert model.model.embedding.weight is model.model.head.weight
        assert torch.equal(model.model.embedding.weight,expected)
        mismatch=root/"contradictory_alias.safetensors"
        save_file({"head.weight":expected,"embedding.weight":expected+1},str(mismatch))
        try: strict_load(model,mismatch,sha(mismatch))
        except ValueError: pass
        else: raise AssertionError("Contradictory aliases accepted")
        independent=torch.nn.Module()
        independent.model=torch.nn.Module()
        independent.model.embedding=torch.nn.Embedding(3,2)
        independent.model.head=torch.nn.Linear(2,3,bias=False)
        try: strict_load(independent,weights,sha(weights))
        except ValueError: pass
        else: raise AssertionError("Missing independent parameter treated as tied")
    result=dict(status="REAL_SAFETENSORS_TIED_PARAMETER_IDENTITY_REGRESSION_PASS",
                single_stored_alias_reconstructed=True,conflicting_alias_rejected=True,
                missing_untied_parameter_rejected=True,actual_pi0_model_constructed=False,
                reason="777-key official base header stores only one tied PaliGemma token embedding alias")
    write(output,result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);a=p.parse_args()
    print(__import__("json").dumps(run(a.output)))
