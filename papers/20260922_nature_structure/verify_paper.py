"""Check generated quantitative quotations, source identities, article structure and asset links."""
import argparse
import json
import re
import hashlib
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def verify(path):
    text=path.read_text(encoding='utf-8')
    tokens=json.loads((HERE/'evidence/quoted_values.json').read_text())
    template=(HERE/'manuscript.template.md').read_text(encoding='utf-8')
    expected=template
    for key,value in tokens.items():expected=expected.replace('{{'+key+'}}',value)
    assert text==expected,'manuscript differs from its source-derived template; rebuild or update deliberately'
    source=json.loads((HERE/'evidence/source_audit.json').read_text())
    for name,wanted in source['input_hashes'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==wanted, name
    assert sum(row['records'] for row in source['nodes'])==25500
    assert len(source['nodes'])==18
    sections=['## Main text','## References','## Tables','## Figure legends','## Methods',
              '### Data availability','### Code availability','## Acknowledgements','## Funding',
              '## Author contributions','## Competing interests','## Additional information']
    positions=[text.index(section) for section in sections]
    assert positions==sorted(positions),'article sections out of order'
    assert not re.search(r'[\u3400-\u9fff]',text),'manuscript is not entirely English'
    assert text.count('![Local policy response]')==1
    images=re.findall(r'!\[[^]]*\]\(([^)]+)\)',text)
    assert len(images)==4
    assert all((HERE/name).is_file() for name in images)
    assert 'has no formal results in this manuscript' in text
    assert 'have not been deposited in a public archive' in text
    assert 'within this three-member family' in text
    assert 'shared random stream' in text
    assert len(re.findall(r'^\d+\. ',text,re.M))==6
    counts=['79/100','74/100','83/100','22/100','29/100','70/100','13/100','35/100','63/100']
    assert all(count in text for count in counts)
    html=(HERE/'manuscript_en.html').read_text(encoding='utf-8')
    assert html.count('data:image/png;base64,')==4
    return {'verdict':'PASS','source_files_checked':len(source['input_hashes']),
            'record_count':25500,'structure_sections':len(sections),'main_figures':4,
            'quantitative_template_fields':len(tokens),
            'scope':'text/source consistency; neither submission readiness nor independent scientific replication'}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--manuscript',type=Path,default=HERE/'manuscript_en.md')
    args=parser.parse_args();result=verify(args.manuscript)
    if args.manuscript.resolve()==(HERE/'manuscript_en.md').resolve():
        (HERE/'evidence/verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
