import argparse
import json
from pathlib import Path
from .manifest import verify

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args()
    m=verify(a.root)
    print(json.dumps(dict(status="PAYLOAD_HASHES_VERIFIED_NOT_GPU_QUALIFIED",
                         contract_id=m["contract_id"],assets=len(m["assets"])),indent=2))

if __name__ == "__main__":
    main()

