"""One bounded consumer restore of the already delivered common dataset."""
import json
from pathlib import Path
import shutil
import time
from .platform_v1.data_transport import Boundary,restore_dataset
from .platform_v1.binding import finalize_data
from research.pusht_act_pool_20261021.portable_unit.manifest import stage

ROOT=Path(__file__).resolve().parents[2]

def main():
    from scripts.colab_maintenance_20261021.storage.mainline_access_v4 import export_mainline,READER_REL,READER_SHA
    from scripts.colab_maintenance_20261021.storage.readonly_drive import create
    from research.pusht_dataset192_export_fix_20261023 import transport_put_v4 as transport
    from research.pusht_dataset192_mainline_recovery_v7_20261023.route import FrozenRoute
    delivery=ROOT/'reports/pi0_min_train_20261021/mainline_delivery_20261025_001'
    report=ROOT/'reports/pi0_min_train_20261021/data_restore_20261025_001'
    target=ROOT/'.runtime/pi0_data_restore_20261025_001'
    if target.exists() or report.exists():raise FileExistsError('Existing restore; inspect rather than replay')
    if shutil.disk_usage(ROOT).free<8*1024**3:raise ValueError('Insufficient restore disk reserve')
    report.mkdir();target.mkdir();started=time.monotonic()
    try:
        route=FrozenRoute(transport,export_mainline)
        access=route.export(report/'ACCESS_EXPORT.json',minimum=3500)
        if access.get('status')!='MAINLINE_ACCESS_V2_READY':raise ValueError('Read access unavailable')
        session=route.session()
        reader=create(ROOT/READER_REL,READER_SHA,access['access_path'],session=session)
        def ensure():
            route.check()
            if time.monotonic()-started>3300:raise TimeoutError('Finite restore window exceeded')
        count=0
        class ObservedReader:
            def verify_bytes(self,*args):
                nonlocal count
                result=reader.verify_bytes(*args);count+=1
                with (report/'OBJECT_READBACK.jsonl').open('a',encoding='utf-8') as log:
                    log.write(json.dumps({'object':count,'bytes':result,'sha256':args[1],'elapsed_seconds':time.monotonic()-started})+'\n')
                return result
        ref=json.loads((delivery/'DATASET_PROVIDER_REF.json').read_text())
        restore_dataset(ref,ObservedReader,Boundary(ensure),target/'dataset.tar',target/'descriptor.json',report/'TRANSPORT.json')
        unpacked=stage(target/'dataset.tar',ref['artifact']['sha256'],target/'unpacked')
        plan=ROOT/'plans/pi0_min_train_20261021'
        result=finalize_data(ROOT,plan/'SCIENCE_PLATFORM_CASE_002.json',plan/'SCIENCE_HOST_TEMPLATE_002.json',
            delivery,unpacked,delivery/'INTERFACE.json',report/'bound',report/'TRANSPORT.json')
        (report/'FINAL.json').write_text(json.dumps({'status':'DATA_BOUND_NOT_TRAINING',**result},indent=2))
        print('DATA_BOUND_NOT_TRAINING')
    except BaseException as error:
        (report/'ERROR.json').write_text(json.dumps({'error_type':type(error).__name__,'elapsed_seconds':time.monotonic()-started,
            'status':'RESTORE_STOPPED_PRESERVE_PARTIAL_NO_REPLAY'},indent=2))
        print(type(error).__name__)
        raise SystemExit(1)

if __name__=='__main__':main()
