"""Build a Nature-structured empirical manuscript from committed records; no experiment is launched."""
import base64
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from spatial.core import digest, file_hash, read_json, wilson

STUDY = ROOT / 'runs/student_campaign_20260910_095428_89133ce2'
GROUPS = ('current_support', 'random', 'stratified')
LABELS = {'current_support': 'Home-only', 'random': 'Random', 'stratified': 'Balanced'}
SEEDS = (101, 202, 303)
REGIONS = ('home', 'interp10', 'train20', 'extra30')
INPUTS = {}
AUDITS = []


def read_node(path):
    jobs = read_json(path / 'jobs.json')
    by_key = {j['key']: j for j in jobs}
    assert len(by_key) == len(jobs), path
    rows, hashes = [], []
    for p in sorted((path / 'episodes').glob('*.json')):
        row = read_json(p)
        job = by_key[row['key']]
        assert p.stem == job['key'] and row['job_hash'] == digest(job), p
        assert row['seed'] == job['seed'] and row['variant'] == job['variant'], p
        assert row['condition'] == job['condition']['id'], p
        rows.append(row)
        hashes.append((p.name, file_hash(p)))
    assert len(rows) == len(jobs) == len({r['key'] for r in rows}), path
    gate = read_json(path / 'gate.json')
    assert gate['verdict'] == 'PASS' and gate['observed'] == len(rows), path
    assert gate['valid'] == sum(r['valid'] for r in rows), path
    assert gate['successes'] == sum(r['valid'] and r['success'] for r in rows), path
    for name in ('jobs.json', 'gate.json'):
        INPUTS[str((path / name).relative_to(ROOT))] = file_hash(path / name)
    AUDITS.append({'node': str(path.relative_to(ROOT)), 'records': len(rows),
                   'record_bundle_sha256': digest(hashes), 'valid': gate['valid'],
                   'successes': gate['successes'],
                   'scope': 'all episode JSON identity/counts; no new trace replay or full trace rehash'})
    return rows


def csv_write(name, rows):
    path = HERE / 'tables' / name
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def exact_p(gain, loss):
    n = gain + loss
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(gain, loss) + 1)) / 2**n) if n else 1.


def holm(rows):
    ordered = sorted(range(len(rows)), key=lambda i: rows[i]['p'])
    previous = 0.
    for rank, i in enumerate(ordered):
        previous = max(previous, min(1., (len(rows) - rank) * rows[i]['p']))
        rows[i]['holm_p'] = previous


def evidence():
    local = read_node(STUDY / 'local_confirmation')
    local_groups = defaultdict(dict)
    for row in local:
        local_groups[(row['variant'], row['condition'])][row['seed']] = row
    local_table = [{'mode': mode, 'condition': condition,
                    'successes': sum(r['success'] and r['valid'] for r in rows.values()),
                    'valid': sum(r['valid'] for r in rows.values())}
                   for (mode, condition), rows in sorted(local_groups.items())]
    comparisons = []
    for condition, first in [('target_x_p020', 'act_a0'), ('target_x_p020', 'act_a2'),
                              ('joint_x_p020', 'act_a2')]:
        a, b = local_groups[first, condition], local_groups['diffusion', condition]
        keys = [k for k in a.keys() & b.keys() if a[k]['valid'] and b[k]['valid']]
        gain = sum(b[k]['success'] and not a[k]['success'] for k in keys)
        loss = sum(a[k]['success'] and not b[k]['success'] for k in keys)
        comparisons.append({'condition': condition, 'first': first, 'second': 'diffusion',
                            'pairs': len(keys), 'gain': gain, 'loss': loss,
                            'difference_pp': 100 * (gain - loss) / len(keys), 'p': exact_p(gain, loss)})
    holm(comparisons)
    all_rows, regional, execution = [], [], []
    for group in GROUPS:
        for seed in SEEDS:
            rows = read_node(STUDY / f'eval_{group}_{seed}')
            all_rows += [dict(group=group, training_seed=seed, **{k: r[k] for k in
                          ('variant', 'condition', 'seed', 'key', 'valid', 'success')}) for r in rows]
            mode_rates = {}
            for mode in ('act_a0', 'act_a2'):
                conditions = sorted({r['condition'] for r in rows if r['variant'] == mode})
                rates = {}
                for condition in conditions:
                    part = [r for r in rows if r['variant'] == mode and r['condition'] == condition and r['valid']]
                    rates[condition] = sum(r['success'] for r in part) / len(part)
                mode_rates[mode] = statistics.mean(rates.values())
                for region in REGIONS:
                    names = [name for name in conditions if (name == 'home' if region == 'home' else
                             name.endswith({'interp10': '010', 'train20': '020', 'extra30': '030'}[region]))]
                    regional.append({'group': group, 'seed': seed, 'mode': mode, 'region': region,
                                     'macro_rate': statistics.mean(rates[name] for name in names)})
            execution.append({'group': group, 'seed': seed, 'a0': mode_rates['act_a0'],
                              'a2': mode_rates['act_a2'],
                              'difference_pp': 100 * (mode_rates['act_a0'] - mode_rates['act_a2'])})
    summaries = []
    for mode in ('act_a0', 'act_a2'):
        for group in GROUPS:
            for region in REGIONS:
                rates = [r['macro_rate'] for r in regional if (r['mode'], r['group'], r['region']) == (mode, group, region)]
                summaries.append({'mode': mode, 'group': group, 'region': region,
                                  'mean': statistics.mean(rates), 'sd': statistics.stdev(rates)})
    previous = ROOT / 'reports/final_review_20260917/tables/all_modes_summary.csv'
    INPUTS[str(previous.relative_to(ROOT))] = file_hash(previous)
    for old in csv.DictReader(previous.open(encoding='utf-8-sig')):
        new = next(r for r in summaries if (r['mode'],r['group'],r['region']) == (old['mode'],old['group'],old['region']))
        assert abs(new['mean'] - float(old['mean_macro'])) < 1e-12
        assert abs(new['sd'] - float(old['sd_runs'])) < 1e-12
    recipes = []
    for seed in range(4301, 4305):
        sets = []
        for updates in (1000, 4000):
            rows = read_node(ROOT / f'runs/n8b_replicate_{updates}u_b10/eval_i_d24_{seed}_r{updates}')
            sets.append({r['seed']: r for r in rows if r['valid']})
        a, b = sets
        keys = a.keys() & b.keys()
        gain = sum(b[k]['success'] and not a[k]['success'] for k in keys)
        loss = sum(a[k]['success'] and not b[k]['success'] for k in keys)
        recipes.append({'seed': seed, 'short_success': sum(r['success'] for r in a.values()),
                        'long_success': sum(r['success'] for r in b.values()), 'valid': len(keys),
                        'gain': gain, 'loss': loss, 'difference_pp': 100*(gain-loss)/len(keys),
                        'p': exact_p(gain,loss)})
    holm(recipes)
    selection_path = ROOT / 'reports/final_review_20260917/tables/training_selection.csv'
    INPUTS[str(selection_path.relative_to(ROOT))] = file_hash(selection_path)
    selection = list(csv.DictReader(selection_path.open(encoding='utf-8-sig')))
    assert sorted(int(r['selected_step']) for r in selection) == [2000]*2+[3000]*5+[4000]*2
    csv_write('training_selection.csv', selection)
    manifests = {}
    for group in GROUPS:
        for seed in SEEDS:
            path = STUDY / f'train_{group}_{seed}/manifest.json'
            manifests[str(path.relative_to(ROOT))] = read_json(path)
            INPUTS[str(path.relative_to(ROOT))] = file_hash(path)
    for seed in range(4301,4305):
        for updates in (1000,4000):
            path=ROOT/f'runs/n8b_replicate_{updates}u_b10/train_b_d24_{seed}_r{updates}/manifest.json'
            manifests[str(path.relative_to(ROOT))]=read_json(path)
            INPUTS[str(path.relative_to(ROOT))]=file_hash(path)
    (HERE/'evidence/training_manifests.json').write_text(json.dumps(manifests,indent=2)+'\n',encoding='utf-8')
    csv_write('local_confirmation.csv', local_table)
    csv_write('local_contrasts.csv', comparisons)
    csv_write('student_records.csv', all_rows)
    csv_write('student_regions.csv', regional)
    csv_write('student_summary.csv', summaries)
    csv_write('execution_modes.csv', execution)
    csv_write('diffusion_recipes.csv', recipes)
    return dict(local=local_table, comparisons=comparisons, student=all_rows, regions=regional,
                summary=summaries, execution=execution, recipes=recipes)


def plots(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none'})
    colors = ['#2563a6','#c45f26','#24866d']
    def save(fig, name):
        fig.tight_layout()
        for ext in ('png','svg'):
            fig.savefig(HERE/'figures'/f'{name}.{ext}',dpi=190,bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2,3.6))
    conditions=['home','target_x_p020','joint_x_p020']
    for offset,(mode,label,color) in enumerate(zip(('act_a0','act_a2','diffusion'),('ACT A0','ACT A2','Diffusion'),colors)):
        for x,cond in enumerate(conditions):
            row=next(r for r in data['local'] if (r['mode'],r['condition'])==(mode,cond))
            rate=row['successes']/row['valid'];lo,hi=wilson(row['successes'],row['valid'])
            ax.errorbar(x+(offset-1)*.18,rate*100,yerr=[[100*(rate-lo)],[100*(hi-rate)]],fmt='o',color=color,
                        capsize=3,label=label if x==0 else None)
    ax.set_xticks(range(3),['Home','Target x +20 mm','Joint x +20 mm'])
    ax.set_ylabel('Success (%)');ax.set_ylim(0,100);ax.legend(frameon=False,ncol=3,loc='upper center')
    save(fig,'fig1_local_response')
    fig,axes=plt.subplots(1,2,figsize=(8,3.7),sharey=True)
    for ax,mode in zip(axes,('act_a0','act_a2')):
        for gi,group in enumerate(GROUPS):
            for seed in SEEDS:
                values=[next(r['macro_rate'] for r in data['regions'] if (r['mode'],r['group'],r['seed'],r['region'])==(mode,group,seed,region))*100 for region in REGIONS]
                ax.plot([x+(gi-1)*.12 for x in range(4)],values,'o-',color=colors[gi],alpha=.32,lw=.8,ms=3)
            values=[next(r['mean'] for r in data['summary'] if (r['mode'],r['group'],r['region'])==(mode,group,region))*100 for region in REGIONS]
            ax.plot([x+(gi-1)*.12 for x in range(4)],values,'s-',color=colors[gi],lw=1.8,ms=4,label=LABELS[group])
        ax.set_title(mode.replace('act_','ACT ').upper());ax.set_xticks(range(4),['Home','±10 mm','±20 mm','±30 mm']);ax.set_ylim(0,55)
    axes[0].set_ylabel('Condition-macro success (%)');axes[1].legend(frameon=False,fontsize=8)
    save(fig,'fig2_coverage')
    fig,ax=plt.subplots(figsize=(7.2,3.8))
    for i,row in enumerate(data['execution']):
        ax.barh(i,row['difference_pp'],color=colors[GROUPS.index(row['group'])],height=.6)
        ax.text(row['difference_pp']+(.2 if row['difference_pp']>=0 else -.2),i,f'{row["difference_pp"]:+.2f}',va='center',ha='left' if row['difference_pp']>=0 else 'right',fontsize=8)
    ax.set_yticks(range(9),[f'{LABELS[r["group"]]} / {r["seed"]}' for r in data['execution']]);ax.invert_yaxis();ax.axvline(0,color='#555',lw=.8)
    ax.set_xlim(-4,14);ax.set_xlabel('A0 minus A2 condition-macro success (percentage points)')
    save(fig,'fig3_execution')
    fig,axes=plt.subplots(1,2,figsize=(8,3.6))
    for i,row in enumerate(data['recipes']):
        rates=[row['short_success']/row['valid']*100,row['long_success']/row['valid']*100]
        axes[0].plot([0,1],rates,'o-',label=str(row['seed']))
        axes[1].bar(i,row['difference_pp'],color=colors[0]);axes[1].text(i,row['difference_pp']+.25,f'{row["gain"]}/{row["loss"]}',ha='center',fontsize=8)
    axes[0].set_xticks([0,1],['1,000 updates\n1,000 schedule','4,000 updates\n4,000 schedule']);axes[0].set_ylabel('Home success (%)');axes[0].set_ylim(0,22);axes[0].legend(title='Optimizer seed',frameon=False,fontsize=7)
    axes[1].set_xticks(range(4),[str(r['seed']) for r in data['recipes']]);axes[1].set_ylabel('Paired gain (percentage points)');axes[1].set_ylim(0,18);axes[1].set_xlabel('Optimizer seed; labels show gain/loss pairs')
    save(fig,'fig4_recipe')


def manuscript(data):
    lookup={(r['mode'],r['group'],r['region']):r for r in data['summary']}
    tokens={}
    for (mode,group,region),row in lookup.items():
        tokens[f'{mode}_{group}_{region}']=f'{100*row["mean"]:.2f}'
    valid=sum(r['valid'] for r in data['student'])
    tokens.update(student_attempts=f'{len(data["student"]):,}',student_valid=f'{valid:,}',
                  student_excluded=str(len(data['student'])-valid),
                  a0_total=str(sum(r['valid'] and r['success'] for r in data['student'] if r['variant']=='act_a0')),
                  a2_total=str(sum(r['valid'] and r['success'] for r in data['student'] if r['variant']=='act_a2')),
                  per_mode_valid=f'{valid//2:,}',a0_favours=str(sum(r['difference_pp']>0 for r in data['execution'])))
    short=statistics.mean(r['short_success']/r['valid'] for r in data['recipes'])*100
    long=statistics.mean(r['long_success']/r['valid'] for r in data['recipes'])*100
    tokens.update(recipe_short=f'{short:.2f}',recipe_long=f'{long:.2f}',recipe_difference=f'{long-short:.2f}',recipe_ratio=f'{long/short:.2f}')
    table=['| Optimizer seed | Short recipe | Long recipe | Difference (pp) | Gain / loss | Exact P | Holm P |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for row in data['recipes']:
        table.append(f'| {row["seed"]} | {row["short_success"]}/{row["valid"]} | {row["long_success"]}/{row["valid"]} | +{row["difference_pp"]:.2f} | {row["gain"]} / {row["loss"]} | {row["p"]:.6g} | {row["holm_p"]:.6g} |')
    tokens['recipe_table']='\n'.join(table)
    text=(HERE/'manuscript.template.md').read_text(encoding='utf-8')
    used=re.findall(r'\{\{(\w+)\}\}',text)
    assert not set(used)-tokens.keys(),set(used)-tokens.keys()
    for key,value in tokens.items():text=text.replace('{{'+key+'}}',value)
    assert not re.search(r'[\u3400-\u9fff]',text)
    (HERE/'manuscript_en.md').write_text(text,encoding='utf-8')
    (HERE/'evidence/quoted_values.json').write_text(json.dumps({key:tokens[key] for key in used},indent=2)+'\n',encoding='utf-8')
    return text


def html(text):
    import markdown
    content=markdown.markdown(text,extensions=['tables','fenced_code'])
    def image(match):
        p=HERE/match.group(1)
        return 'src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'"'
    content=re.sub(r'src="(figures/[^\"]+\.png)"',image,content)
    css='''@page{size:A4;margin:22mm}body{background:#eee;color:#171717;font:16px/2 Georgia,serif}
main{max-width:840px;margin:30px auto;padding:55px;background:white}h1{font-size:30px;line-height:1.3}
h2{font-size:22px;margin-top:32px}h3{font-size:18px}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font:12px/1.6 Arial,sans-serif}th,td{padding:6px;border-bottom:1px solid #bbb}a{color:#174d78}p{orphans:3;widows:3}
@media print{body{background:white;font-size:11pt}main{padding:0;margin:0;max-width:none}h1{font-size:20pt}h2,h3{break-after:avoid}img,table{break-inside:avoid}a{color:inherit}}'''
    (HERE/'manuscript_en.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Spatial and recipe sensitivity in visuomotor imitation</title><style>'+css+'</style><main>'+content+'</main></html>',encoding='utf-8')


def main():
    for name in ('tables','figures','evidence'):(HERE/name).mkdir(parents=True,exist_ok=True)
    data=evidence();plots(data);text=manuscript(data);html(text)
    snapshot={'nodes':AUDITS,'input_hashes':INPUTS,'generated_from':'committed episode JSON and frozen jobs',
              'scope':'Local confirmation, nine-student study and four new Diffusion recipe pairs; no N9 formal outcomes',
              'local_contrasts':data['comparisons'],'diffusion_contrasts':data['recipes']}
    (HERE/'evidence/source_audit.json').write_text(json.dumps(snapshot,indent=2)+'\n',encoding='utf-8')
    summary=text.split('**Summary**\n\n**')[1].split('**')[0]
    main_text=text.split('## Main text')[1].split('## References')[0]
    assert len(summary.split())<=200
    metrics={'nodes':len(AUDITS),'raw_episode_records_checked':sum(r['records'] for r in AUDITS),
             'summary_words':len(summary.split()),'main_text_words':len(main_text.split()),
             'total_words':len(text.split()),'main_figures':4,'n9_formal_results_included':False}
    (HERE/'evidence/build_receipt.json').write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':main()
