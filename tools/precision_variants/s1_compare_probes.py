"""Compare probe artifacts after an explicitly authorized serialized GPU run."""
from pathlib import Path
from array import array
import json
import math
import struct
import sys

BUILD=Path(__file__).resolve().parent/'s1_build'

def difference(reference,current):
    changed=0;max_abs=0.;max_relative=0.;nonfinite=0
    for a,b in zip(reference,current):
        if a!=b and not(math.isnan(a) and math.isnan(b)):changed+=1
        if math.isfinite(a) and math.isfinite(b):
            delta=abs(a-b);max_abs=max(max_abs,delta)
            if a:max_relative=max(max_relative,delta/abs(a))
        else:nonfinite+=1
    return {'changed_values':changed,'max_absolute':max_abs,'max_relative':max_relative,'nonfinite_pairs':nonfinite}

report={'baseline':'1abcee21','lps':{},'dark':{}}
for precision in ['fp64','df64','fp32']:
    fields=[]
    for ref in sorted(BUILD.glob('reference.*.f*')):
        suffix=ref.name[len('reference'):]
        candidate=BUILD/(precision+suffix)
        if not candidate.exists():raise FileNotFoundError(candidate)
        original=ref.read_bytes();updated=candidate.read_bytes();assert len(original)==len(updated)
        code='f' if ref.suffix=='.f32' else 'd'
        a=array(code);a.frombytes(original);b=array(code);b.frombytes(updated)
        row={'field':suffix.split('.')[1],'elements':len(a),'bitwise_equal':original==updated,**difference(a,b)}
        if 'lines_' in row['field']:
            row['iteration_changes']=sum(a[i]!=b[i] for i in range(2,len(a),3))
            row['max_iterations']=max(b[2::3],default=0)
        fields.append(row)
    report['lps'][precision]={'fields':fields,'changed_fields':sum(not f['bitwise_equal'] for f in fields)}
    ref=[json.loads(line) for line in (BUILD/'dark_reference.jsonl').read_text().splitlines()]
    current=[json.loads(line) for line in (BUILD/f'dark_{precision}.jsonl').read_text().splitlines()]
    cases=[]
    for a,b in zip(ref[1:-1],current[1:-1]):
        assert (a['case'],a['schedule'])==(b['case'],b['schedule'])
        case={'case':a['case'],'schedule':a['schedule'],'channels':[]}
        if 'failure' in a or 'failure' in b:
            case['reference_failure']=a.get('failure');case['failure']=b.get('failure');cases.append(case);continue
        case['disabled_changed']=a['disabled']!=b['disabled']
        for ac,bc in zip(a['channels'],b['channels']):
            # Use serialized IEEE bits for exact Float32 factor differences;
            # the readable nine-digit decimal is only a display value.
            ac['factor']=struct.unpack('<f',bytes.fromhex(ac['factor_bits'])[::-1])[0]
            bc['factor']=struct.unpack('<f',bytes.fromhex(bc['factor_bits'])[::-1])[0]
            record={key:bc[key]-ac[key] for key in ['evaluations','retained','factor','median','mad','threshold']}
            record['bitwise_equal']=all(ac[key]==bc[key] for key in ['factor_bits','median_bits','mad_bits','threshold_bits','evaluations','retained'])
            case['channels'].append(record)
        cases.append(case)
    report['dark'][precision]={'cases':cases,'failures':current[-1]['failures']}

output=BUILD/'comparison.json';output.write_text(json.dumps(report,indent=2))
print(output)
print(json.dumps({p:{'lps_changed_fields':report['lps'][p]['changed_fields'],'dark_changed_channels':sum(not c['bitwise_equal'] for case in report['dark'][p]['cases'] for c in case['channels']),'dark_failures':report['dark'][p]['failures']} for p in ['fp64','df64','fp32']},indent=2))
if report['lps']['fp64']['changed_fields'] or any(not c['bitwise_equal'] for case in report['dark']['fp64']['cases'] for c in case['channels']):
    raise SystemExit('FP64 probe differs from the frozen baseline')
