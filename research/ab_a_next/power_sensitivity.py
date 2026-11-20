"""Finite CPU design simulation; no scientific labels or policy calls are created."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import numpy as np


def exact_two_sided_table(n):
    table=np.ones((n+1,n+1),dtype=np.float64)
    for discordant in range(1,n+1):
        cumulative=0.
        for minority in range(discordant//2+1):
            cumulative+=math.comb(discordant,minority)/2**discordant
            value=min(1.,2*cumulative)
            table[discordant,minority]=value
            table[discordant,discordant-minority]=value
    return table


def run():
    seed,replicates=2611120201,5000
    roots=[24,48,96,192,384]
    scenarios=[('NULL_SYMMETRIC',.05,.05),('DELTA_005',.10,.05),('DELTA_010',.15,.05),('DELTA_020',.25,.05)]
    rng=np.random.default_rng(seed);table=exact_two_sided_table(max(roots));rows=[]
    for label,positive,negative in scenarios:
        for missing in (0.,.1):
            for n in roots:
                observed=rng.binomial(n,1-missing,size=replicates)
                nonzero=rng.binomial(observed,positive+negative)
                plus=rng.binomial(nonzero,positive/(positive+negative))
                rejection=table[nonzero,plus]<.05
                power=float(rejection.mean())
                rows.append(dict(scenario=label,replace_positive_probability=positive,continue_positive_probability=negative,
                    true_root_mean_delta=positive-negative,planned_roots=n,missing_probability=missing,
                    mean_observed_roots=float(observed.mean()),mean_discordant_roots=float(nonzero.mean()),
                    two_sided_exact_sign_rejection_probability=power,monte_carlo_standard_error=math.sqrt(power*(1-power)/replicates)))
    result=dict(schema='ab-a-next-root-power-sensitivity-v1',status='DESIGN_SIMULATION_ONLY',
        observed_utc=datetime.now(timezone.utc).isoformat(),seed=seed,replicates_per_scenario=replicates,rows=rows,
        unit='One physical root; two policy heads are perfectly correlated and never counted as two independent roots',
        test='Two-sided exact paired sign test at0.05, ignoring zero differences; single primary contrast only',
        assumptions=['Hypothetical independent root clusters','Each root label is -1/0/+1','Missingness independent of treatment and outcome',
                     'Two fixed policy heads share each root sign; actual head heterogeneity will require cluster inference'],
        interpretation='Sensitivity planning. A03 natural-schedule labels are not full-prefix effect estimates. Missingness that depends on treatment is not covered.',
        selected_new_root_count=None,selected_scientific_budget=None,execution_enabled=False,
        new_native_controls=0,new_model_queries=0,new_optimizer_updates=0)
    output=Path('reports/ab_a_next/power_sensitivity_001');output.mkdir(parents=True,exist_ok=False)
    (output/'POWER_SIMULATION.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    lines=['# Root-cluster design sensitivity','','This CPU simulation is planning only. It does not generate task outcomes or choose a new root count. The two fixed heads are treated as perfectly correlated within each root. A root is never counted twice.','','| Hypothetical delta | Missing | Roots | Exact-test rejection probability | Monte Carlo SE |','|---|---:|---:|---:|---:|']
    for row in rows:lines.append('| {true_root_mean_delta:.2f} | {missing_probability:.1f} | {planned_roots} | {two_sided_exact_sign_rejection_probability:.3f} | {monte_carlo_standard_error:.3f} |'.format(**row))
    lines+=['','A small pilot can reveal label variation but cannot establish a small reliable method gain. Large root counts may be scientifically useful yet unaffordable; no new runtime throughput, archive quota or scientific budget has been measured for the full-prefix protocol. Final roots and spending stay unset until exclusions, actual rehearsal throughput and a prospective contract are ready. The null scenario estimates this simplified test\'s false-positive behavior; it is not a validation of future dataset assumptions.']
    (output/'POWER_SIMULATION.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return dict(status=result['status'],scenario_rows=len(rows),seed=seed,replicates=replicates,root_count_selected=False)


if __name__=='__main__':print(json.dumps(run()))
