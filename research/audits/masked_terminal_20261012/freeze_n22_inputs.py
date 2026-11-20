"""Pin transitive encoder inputs before first launch; never revise a live run."""
from pathlib import Path
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.p1_closeout import contract
from research.fixed_cadence_tail import config

def main():
    if (config.RUN/'PIPELINE_STATE.json').exists():raise ValueError('N22 has launched; immutable contract')
    cfg=config.load();config.validate(cfg)
    protocol=bridge.load_protocol()
    additional=[bridge.PROTOCOL_PATH,
        common.ROOT/'research/deployment_efficiency/g05_teacher_cache.py',
        common.ROOT/'research/deployment_efficiency/g05_contract.py',
        common.ROOT/'research/deployment_efficiency/g05_protocol.py']
    for p in additional:cfg['inputs'][str(p)]=common.sha256_file(p)
    for name,pin in protocol['teacher']['files'].items():
        p=Path(protocol['teacher']['weights_path'])/name;actual=common.sha256_file(p)
        if actual!=pin['sha256']:raise ValueError('encoder model drift: '+name)
        cfg['inputs'][str(p)]=actual
    cfg['encoder_protocol_sha256']=common.sha256_file(bridge.PROTOCOL_PATH)
    cfg['encoder_weights_sha256']=protocol['teacher']['weights_sha256']
    cfg['digest']=contract.digest({k:v for k,v in cfg.items() if k!='digest'})
    common.write_json(config.PLAN/'CONTRACT.json',cfg);config.validate(cfg)
    print('N22 FINAL INPUT FREEZE',cfg['digest'])

if __name__=='__main__':main()
