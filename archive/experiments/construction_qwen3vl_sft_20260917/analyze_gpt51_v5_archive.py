"""Audit supplied GPT VQA evidence without API calls or changing the frozen metric."""
import json,sys,re,hashlib,statistics
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime
root=Path(__file__).resolve().parents[2]
code=root/'experiments/construction_qwen3vl_sft_20260917'
sys.path.insert(0,str(code))
from object_matching_v2 import ObjectOntology,match_objects
from situation_prompt_v5 import parse_structure,build_prompt
p=code/'server_evidence/gpt51_v5_20260918'
load=lambda n:json.loads((p/n).read_text())
status=load('status_details.json'); boxes=load('bbox_details.json'); bert=load('bertscore_details.json')['rows']; comp=[json.loads(x) for x in (p/'comparison.jsonl').read_text().splitlines()]; identity=load('identity.json')
assert len({v['id'] for v in comp})==1647
for data in [status,boxes,bert,comp]: assert [v['id'] for v in data]==identity['ids']
sby={v['id']:v for v in status};bby={v['id']:v for v in bert}
cm=Counter((s['reference'],s['prediction']) for s in status)
classes={}
for label in ['normal','abnormal']:
 tp=cm[label,label]; support=sum(v for (a,b),v in cm.items() if a==label);pred=sum(v for (a,b),v in cm.items() if b==label)
 precision=tp/pred;recall=tp/support
 classes[label]=dict(support=support,predicted=pred,tp=tp,precision=precision,recall=recall,f1=2*precision*recall/(precision+recall))
unknown=Counter();warnings=Counter();gt=Counter();gtmatched=Counter();known=0;geometry=Counter();coord_errors=[];formatbad=[];promptbad=[];gt_errors=[];case=[]
onto=ObjectOntology.load(code/'object_ontology_v2.json')
for c,b in zip(comp,boxes):
 wh=re.search(r'width=(\d+), height=(\d+)',c['question']);w,h=map(int,wh.groups())
 if build_prompt({'width':w,'height':h})!=c['question']:promptbad.append(c['id'])
 if not parse_structure(c['gpt_answer'])['valid_structure']:formatbad.append(c['id'])
 entries=re.findall(r'Object:\s*([^;\n]+);\s*Box:\s*\[([^\]]+)\]',c['gpt_answer'])
 converted=[(name.strip(),[x*w/1000 if i%2==0 else x*h/1000 for i,x in enumerate(map(float,bb.split(',')))]) for name,bb in entries]
 for obj in b['parsed']['objects']:
  if not any(name==obj['name'] and max(abs(x-y) for x,y in zip(coords,obj['bbox_2d']))<1e-6 for name,coords in converted):coord_errors.append(c['id'])
  if not obj['name_resolution']['known']:unknown[obj['name']]+=1
  else:known+=1
 for warn in b['parsed']['warnings']: warnings[str(warn)]+=1
 for obj in b['truth']:gt[obj['name']]+=1
 for m in b['matching']['canonical']['0.5']['matched_pairs']:gtmatched[b['truth'][m['truth_index']]['name']]+=1
 # Check the reference prose coordinates against pixel GT, allowing rounding.
 refs=re.findall(r'Object:\s*([^;\n]+);\s*Box:\s*\[([^\]]+)\]',c['reference_answer'])
 if len(refs)!=len(b['truth']):gt_errors.append(c['id'])
 for (name,bb),obj in zip(refs,b['truth']):
  coords=[x*w/1000 if i%2==0 else x*h/1000 for i,x in enumerate(map(float,bb.split(',')))]
  if name.strip()!=obj['name'] or max(abs(x-y) for x,y in zip(coords,obj['bbox_2d']))>.001:gt_errors.append(c['id'])
 for policy in ['canonical','geometry_only']:
  for th in [.5,.75]:
   m=match_objects(b['parsed']['objects'],b['truth'],th,onto,policy)
   assert m['matched']==b['matching'][policy][str(th)]['matched']
   geometry[policy+'_'+str(th)]+=m['matched']
 rawpred=[dict(o,bbox_2d=[x*1000/w if i%2==0 else x*1000/h for i,x in enumerate(o['bbox_2d'])]) for o in b['parsed']['objects']]
 geometry['diagnostic_treat_raw_as_pixels_05']+=match_objects(rawpred,b['truth'],.5,onto,'geometry_only')['matched']
scenarios=[]
for scenario in sorted(set(c['scenario'] for c in comp)):
 ids=[c['id'] for c in comp if c['scenario']==scenario]; bs=[b for b in boxes if b['scenario']==scenario]
 scenarios.append(dict(scenario=scenario,n=len(ids),accuracy=sum(sby[i]['correct'] for i in ids)/len(ids),bert=statistics.mean(bby[i]['rescaled_f1'] for i in ids),gt=sum(len(b['truth']) for b in bs),matched=sum(b['matching']['canonical']['0.5']['matched'] for b in bs)))
correct=[bby[s['id']]['rescaled_f1'] for s in status if s['correct']];wrong=[bby[s['id']]['rescaled_f1'] for s in status if not s['correct']]
result=dict(timestamp=datetime.now().isoformat(),ids_aligned=True,confusion=[dict(reference=a,prediction=b,count=n) for (a,b),n in cm.items()],classes=classes,accuracy=sum(s['correct'] for s in status)/len(status),macro_f1=statistics.mean(v['f1'] for v in classes.values()),parse_failures=sum(s['prediction'] not in ['normal','abnormal'] for s in status),majority_baseline=max(v['support'] for v in classes.values())/len(status),known=known,unknown_count=sum(unknown.values()),unknown_top=unknown.most_common(20),warnings=dict(warnings),format_invalid_ids=formatbad,prompt_mismatch_ids=promptbad,coordinate_conversion_errors=coord_errors,reference_gt_errors=gt_errors,geometry=dict(geometry),gt_by_type=[dict(name=k,n=n,matched=gtmatched[k]) for k,n in gt.most_common()],scenarios=scenarios,bert_correct_mean=statistics.mean(correct),bert_wrong_mean=statistics.mean(wrong),bert_raw_mean=statistics.mean(b['raw_f1'] for b in bert),bert_rescaled_mean=statistics.mean(b['rescaled_f1'] for b in bert),status_correct_no_matched_bbox=sum(sby[b['id']]['correct'] and b['matching']['canonical']['0.5']['matched']==0 for b in boxes),image_any_matched=sum(b['matching']['canonical']['0.5']['matched']>0 for b in boxes),files_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in p.iterdir() if f.is_file() and f.name!='analysis_audit.json'})
assert abs(result['accuracy']-load('metrics.json')['status_accuracy_diagnostic'])<1e-12
assert sum(len(b['truth']) for b in boxes)==4127
assert abs(result['bert_rescaled_mean']-load('metrics.json')['bertscore']['mean_rescaled_f1'])<1e-12
(p/'analysis_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['scenarios','files_sha256']},ensure_ascii=False,indent=2))
print('BEST',sorted(scenarios,key=lambda s:s['accuracy'],reverse=True)[:10]);print('WORST',sorted(scenarios,key=lambda s:s['accuracy'])[:10])
