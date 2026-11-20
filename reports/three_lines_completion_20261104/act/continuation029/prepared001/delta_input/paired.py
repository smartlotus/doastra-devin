"""Verify inherited measured initial states/pixels before a new model query."""
import hashlib,json
from pathlib import Path
def add(pairs,pixel_pairs,row):
 key=f"{row['root']}:{row['condition']}"
 if key in pairs and pairs[key]!=row['initial_sha256']:raise ValueError('Inherited paired initial states differ')
 if key in pixel_pairs and pixel_pairs[key]!=row['initial_pixels_sha256']:raise ValueError('Inherited paired initial camera pixels differ')
 pairs[key]=row['initial_sha256'];pixel_pairs[key]=row['initial_pixels_sha256']
def initial_pairs(ledger):
 import numpy as np
 from native import COMMIT,validate_commit,digest,read
 pairs={};pixel_pairs={}
 # Historical31 have no local journals. All installed measured original,
 # partial-recovery and native units have their exact actual artifact bytes.
 keys=list(dict.fromkeys(list(ledger.units)+list(ledger.native_units)+list(getattr(ledger,'partial_recoveries',{}))))
 for unit in keys:
  if ledger.state(unit) not in ('SUCCESS','FAILURE','INVALID_INITIAL'):continue
  d=ledger.directory(unit)
  if (d/COMMIT).exists():record=validate_commit(d,ledger.contract,unit)
  elif unit in getattr(ledger,'partial_recoveries',{}):record=read(d/'PARTIAL_BATCH_RECOVERY.json')
  else:record=read(d/'COMMIT.json')
  row=record['row'];assert row['initial_sha256']==digest(read(d/'INITIAL.json'))
  with np.load(d/'INITIAL_PIXELS.npz') as pixels:actual=hashlib.sha256(b''.join(pixels[k].tobytes() for k in ('cam_top','cam_side'))).hexdigest()
  if actual!=row['initial_pixels_sha256']:raise ValueError('Inherited actual initial camera pixels differ')
  add(pairs,pixel_pairs,row)
 return pairs,pixel_pairs
