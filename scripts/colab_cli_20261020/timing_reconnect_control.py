"""Path-scoped reuse of reviewed lifecycle for one explicit additional CPU."""
from scripts.colab_cli_20261020 import saved_timing_control as control

control.PLAN=control.ROOT/'plans/pusht_pool_a160_20261021_v1/timing_attempt002'
control.REPORT=control.ROOT/'reports/pusht_pool_a160_20261021_v1/attempt002/timing_lifecycle/reconnect_attempt002'
control.LOCAL=control.ROOT/'.runtime/pusht_pool_a160_20261021_v1/timing_lifecycle/reconnect_attempt002'
control.ENTRY=control.ROOT/'scripts/colab_cli_20261020/Colab_Timing_Reconnect_CLI.ps1'

if __name__=='__main__':control.main()
