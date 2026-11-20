"""Copy exact new public pi0 bindings; no credential or provider mutation."""
from pathlib import Path
import shutil
from .core import read, sha, write

ROOT=Path(__file__).resolve().parents[2]
PUBLIC=ROOT/"webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021"


def main():
    source=PUBLIC/"drive_transport_models_v2.py"
    namespace=PUBLIC/"qualification/model_namespaces_v2/namespace-pi0.json"
    if sha(source)!="442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1":
        raise ValueError("Public v2 source differs")
    if sha(namespace)!="0a9ab9490488fa5d8114140436ff6fcba643668399f109479387e1ca643cbba8":
        raise ValueError("Published pi0 namespace bytes differ")
    n=read(namespace)
    if n["line"]!="pi0" or n["parent_id"]!="1NM0d_3xEb8J0PQ6syubuKtw69TwA9Wcf":
        raise ValueError("Expected distinct pi0 namespace")
    target=ROOT/"reports/pi0_min_train_20261021/local_assets/storage_v2"
    target.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(source,target/"drive_transport.py")
    shutil.copyfile(namespace,target/"NAMESPACE.json")
    binding=dict(transport_sha256=sha(source),namespace_sha256=sha(namespace),line="pi0",
        public_source_path=source.relative_to(ROOT).as_posix(),
        namespace_source_path=namespace.relative_to(ROOT).as_posix(),
        provider_probe="PUBLIC_PREEXISTING_PROBE_NOT_THIS_VM_PROBE",credentials_included=False)
    write(target/"PUBLIC_STORAGE.json",binding)
    write(ROOT/"reports/pi0_min_train_20261021/PUBLIC_STORAGE_BINDING_R2.json",binding)
    print(str(target))


if __name__=="__main__": main()
