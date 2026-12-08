# jset.py ch pg idx key=json_value ... : edit items[idx] of a page JSON (idx f<n> = free_items[n])
import json,sys
ch,pg,idx=sys.argv[1:4]; p=f'type_es/{ch}/{pg}.json'; d=json.load(open(p,encoding='utf-8'))
it=d['free_items'][int(idx[1:])] if idx.startswith('f') else d['items'][int(idx)]
for kv in sys.argv[4:]:
    k,v=kv.split('=',1)
    if v=='DEL': it.pop(k,None)
    else: it[k]=json.loads(v)
json.dump(d,open(p,'w',encoding='utf-8'),ensure_ascii=False,indent=1); print(json.dumps(it,ensure_ascii=False))
