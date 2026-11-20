"""Named Can kernel V3 controls reuse the existing file-only observer."""
import argparse,json
import windows_diag_operator as old
old.REPORT=old.ROOT/'reports/branch3_can_r2_20261020/can_windows_kernel_v3_20261022'
old.BINDING=old.REPORT/'HOST_BINDING.json'
old.EXPECTED='0d94b087f4b6a25bfb109f2a1fccadf363025b13c692a43b3359105a06bec258'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['status','monitor','stop']);a=p.parse_args()
    if a.operation=='status':print(json.dumps(old.snapshot(),ensure_ascii=False,indent=2))
    elif a.operation=='monitor':old.monitor()
    else:
        final=old.read(old.run_path()/'GUARD_CLOSEOUT_RESULT.json') or {}
        if final.get('release',{}).get('status')=='RELEASE_CONFIRMED':
            print('This exact run was released by guard closeout; no STOP file written')
        else:old.stop()
