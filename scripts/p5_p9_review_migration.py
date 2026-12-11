"""Apply source-verified P5 corrections and P9 crosswalks. Run once on the review branch."""
import json
from collections import Counter
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'website'))
from molecular_data import molecular_documents, read_molecule, collection_path
from molecular_v3 import to_v3, readable_json
from multireference import read_document

GEOMETRIES = json.loads((ROOT / 'geometries/registry.json').read_text())['geometries']
AUDIT = ROOT / 'data/audits'
DATA = ROOT / 'data/properties'

def load(path):
    return json.loads(path.read_text())

def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf8')

CACHE = {}
def molecule(path):
    if path not in CACHE:
        CACHE[path] = read_molecule(ROOT / path)
    return CACHE[path]

def save_molecules():
    for path, doc in CACHE.items():
        (ROOT / path).write_text(readable_json(to_v3(doc, GEOMETRIES))+'\n', encoding='utf8')

def p5_cno():
    path = 'data/json/RAD/CNO.json'
    doc = molecule(path)
    table = read_document(ROOT, ROOT / 'data/cas/docx/cno_mrpt.docx')['tables'][0]
    rules = [('ba7482b9d0c7a0c4acb9', '4Π', 6, 26, 0),
             ('5f4375a96dd9bb8f3d2d', '4Σ+', 7, 28, 0),
             ('8aeaa58d5f5752ee0210', '4Δ', 8, 29, 0),
             ('16eff55c2ef1e7592a0c', '4Σ–(π,3s)', 10, 31, 1)]
    methods = ['CASSCF','CASPT2 (No IPEA)','CASPT2','SC-NEVPT2','PC-NEVPT2','CASPT3 (No IPEA)','CASPT3']
    workbook_methods = ['CASSCF','CASPT2 (No IPEA)','CASPT2 (IPEA)','SC-NEVPT2','PC-NEVPT2','CASPT3 (No IPEA)','CASPT3 (IPEA)']
    ledger=[]
    for sid, term, rowno, workbook_row, variant in rules:
        row = next(row for row in table['rows'] if row['row']==rowno)
        assert row['state'].startswith(term), (row['state'],term)
        state, = [s for s in doc['states'] if s['id']==sid]
        assert state['multiplicity']==4
        t, = [t for t in doc['transitions'] if t['final_state_id']==state['id']]
        for i,(method,wbmethod) in enumerate(zip(methods,workbook_methods)):
            item, = [r for r in t['results'] if r['basis']=='aug-cc-pVTZ' and r['method']==method and r['source']['path']==path]
            sourcecell = chr(ord('K')+i)+str(workbook_row)
            corroboration, = [r for r in t['results'] if r['method']==wbmethod and r['basis']=='aug-cc-pVTZ' and r['source'].get('cell')==sourcecell]
            value=row['energies'][i][variant]['value']
            assert abs(corroboration['value']-value)<1e-8, (state['label'],method,value,corroboration)
            locator={'path':'data/cas/docx/cno_mrpt.docx','table':1,'row':rowno,'column':i+4,'label':row['state'],
                     'source_variant':variant+1,'method_header':table['columns'][i]['header'],'field':item['source']['field']}
            ledger.append({'state_id':state['id'],'label':state['label'],'method':method,'basis':item['basis'],
                           'previous_value':item['value'],'previous_source':item['source'],'value':value,
                           'source':locator,'workbook_source':corroboration['source']})
            item.update(value=value,printed_value=f'{value:.3f}',source=locator)
            item['multireference_source']=locator
            item['settings']={'active_space':{'electrons':15,'orbitals':sum(row['active_space'][variant]['counts'].values()),
                         'orbitals_by_irrep':row['active_space'][variant]['counts']},
                         'state_average_by_irrep':row['state_average'][variant]['counts']}
            if 'ipea_enabled' in table['columns'][i]:
                item['settings']['ipea_shift_hartree']=0.25 if table['columns'][i]['ipea_enabled'] else 0.0
    assert len(ledger)==28 and all(x['previous_value']!=x['value'] for x in ledger)
    save(AUDIT/'p5-cno-multireference-corrections.json',{'reason':'Historical quartets had shifted MR rows. Corrected using DOCX symmetry, state character and exact workbook cells; no TBE changed.','records':ledger})

def add_link(path,kind,target_id,dataset,record_id,geom):
    d=molecule(path)
    target,=[x for x in d[kind] if x['id']==target_id]
    link=dict(path=f'data/properties/{dataset}.json',record_id=record_id,geometry_id=geom)
    links=target.setdefault('property_records',[])
    assert link not in links
    links.append(link)

def energy_matches(source,target):
    out=[]
    seen=set()
    for a in source['results']:
        if a['observable']!='energy' or not isinstance(a['value'],(int,float)): continue
        method=a['method'].removeprefix('LR-')
        for b in target['references']+target['results']:
            key=(method,a['basis'])
            if (b['method']==method and b['basis']==a['basis'] and isinstance(b['value'],(int,float))
                    and abs(a['value']-b['value'])<=0.00100001 and key not in seen):
                out.append(dict(method=method,basis=a['basis'],source=a['value'],quest=b['value']))
                seen.add(key)
    return out

def get_target(path,kind,tid):
    return next(x for x in molecule(path)[kind] if x['id']==tid)

def p9_crosswalk():
    cross=load(AUDIT/'property-state-crosswalk.json')
    # Three source-state label mistakes and one character discrepancy: identical CC energies
    # across three distinct methods uniquely identify the canonical state.
    fixes={
      'properties2021-energy-s6-42':('thioformaldehyde','e50802071efba5cbcbf2','Source B1 vs canonical B2; CC2/CCSD/CC3 exact; source label preserved.'),
      'properties2021-12e3599245d70f81':('thioformaldehyde','e50802071efba5cbcbf2','Linked through identical source S6 state; B1/B2 discrepancy retained.'),
      'properties2021-109b9a21e3719284':('thioformaldehyde','e50802071efba5cbcbf2','Linked through identical source S6 state; B1/B2 discrepancy retained.'),
      'esa-f805327826794ba1':('ammonia','8d95c584a83f39a29750','Source A2 vs canonical A1; CC2/CCSD/CC3 exact and n→3s Rydberg assignment.'),
      'esa-da8e4c34c05da0cf':('ammonia','21e32189cae320565656','Source A2 vs canonical A1; CC2/CCSD/CC3 exact; original label retained.'),
      'esa-8bb41d4b2f84da6b':('diazirine','93e911039de3b84fe545','Identical CC2/CCSD/CC3 and symmetry; source valence vs QUEST Rydberg character remains flagged.')
    }
    for entry in cross['records']:
        if entry['record_id'] not in fixes: continue
        name,tid,note=fixes[entry['record_id']]
        path=f'data/json/MAIN/{name}.json'
        ds=entry['dataset']
        src=load(DATA/(ds+'.json'))
        source=next(r for r in src.get('records',src.get('transitions')) if r['id']==entry['record_id'])
        t=get_target(path,'transitions',tid)
        kind='states' if ds=='properties-2021-excited-dipoles' else 'transitions'
        target_id=t['final_state_id'] if kind=='states' else tid
        assert entry['geometry_id']==t['geometry_id']
        entry.update(status='matched',molecule_file=path,target_kind=kind,target_id=target_id,review_note=note)
        if ds in ('properties-2021-excitation-energies','esa-ground-absorption'):
            matches=energy_matches(source,t)
            assert {'CC2','CCSD','CC3'} <= {m['method'] for m in matches}
            entry['energy_matches']=matches
        entry.pop('reason',None);entry.pop('candidates',None)
        add_link(path,kind,target_id,ds,entry['record_id'],entry['geometry_id'])
    # FCI study: match every excited state with two correlated methods and two bases.
    fci=load(DATA/'fci-2023.json')
    for f in fci['molecules']:
        path=f"data/json/MAIN/{f['molecule_id']}.json"; doc=molecule(path)
        geom=f['canonical_geometry_id']; ds='fci-2023'
        def put(kind, targetid, source, **evidence):
            entry=dict(dataset=ds,record_id=source['id'],geometry_id=geom,source_label=source.get('label',source.get('final_state_label')),
                       status='matched',molecule_file=path,target_kind=kind,target_id=targetid,**evidence)
            cross['records'].append(entry);add_link(path,kind,targetid,ds,source['id'],geom)
        gs,=[s for s in f['states'] if s['kind']=='ground_state']
        assert any(t['initial_state_id']=='gs' and t['geometry_id']==geom for t in doc['transitions'])
        put('states','gs',gs,review_note='Canonical neutral GS coordinate fingerprint verified in fci-geometries.json.')
        for ft in f['transitions']:
            candidates=[]
            for t in doc['transitions']:
                if t['geometry_id']!=geom or t['process']!='vertical_excitation': continue
                s=get_target(path,'states',t['final_state_id'])
                if s['multiplicity']!=1: continue
                mat=energy_matches(ft,t)
                if len({x['method'] for x in mat})>=2 and len({x['basis'] for x in mat})>=2: candidates.append((t,s,mat))
            t,s,mat=candidates[0];assert len(candidates)==1,(path,ft['id'],candidates)
            fs=next(x for x in f['states'] if x['id']==ft['final_state_id'])
            assert fs['multiplicity']==s['multiplicity']
            put('transitions',t['id'],ft,energy_matches=mat,review_note='Unique same-geometry singlet assignment using multiple correlated methods and bases; printed symmetry corroborated in review.')
            put('states',s['id'],fs,review_note=f"Corroborated by FCI transition {ft['id']}.")
    counts={}
    for e in cross['records']:
        c=counts.setdefault(e['dataset'],{'matched':0,'unresolved':0});c[e['status']]+=1
    cross['counts']=counts
    save(AUDIT/'property-state-crosswalk.json',cross)
    # Ground-geometry ESA pairs share exact source-local state IDs with linked
    # absorption rows. Do not invent a reference transition or join across geometries.
    absdata=load(DATA/'esa-ground-absorption.json')['transitions']
    amap={e['record_id']:e for e in cross['records'] if e['dataset']=='esa-ground-absorption' and e['status']=='matched'}
    endpoints={}
    for a in absdata:
        if a['id'] not in amap: continue
        x=amap[a['id']]
        t=get_target(x['molecule_file'],'transitions',x['target_id'])
        key=(a['geometry_id'],a['final_state_id'])
        target=dict(molecule_file=x['molecule_file'],state_id=t['final_state_id'],geometry_id=x['geometry_id'],absorption_record_id=a['id'])
        assert key not in endpoints or endpoints[key]==target
        endpoints[key]=target
    pairs=[]
    for scope in ('esa-ground-geometry','esa-relaxed-absorption','esa-relaxed-geometry'):
        for p in load(DATA/(scope+'.json'))['transitions']:
            a=endpoints.get((p['geometry_id'],p['initial_state_id']))
            b=endpoints.get((p['geometry_id'],p['final_state_id']))
            status='matched' if a and b else 'partial' if a or b else 'unresolved'
            pairs.append(dict(dataset=scope,record_id=p['id'],source_geometry_id=p['geometry_id'],initial_label=p['initial_state_label'],
                              final_label=p['final_state_label'],initial=a,final=b,status=status,
                              reason='Both endpoints corroborated by same-geometry absorption records.' if status=='matched' else
                              'At least one endpoint lacks an independently corroborated canonical state at this geometry; retain the source pair.'))
    paircounts={scope:dict(Counter(p['status'] for p in pairs if p['dataset']==scope)) for scope in sorted({p['dataset'] for p in pairs})}
    save(AUDIT/'property-esa-pair-crosswalk.json',dict(records=pairs,counts=paircounts))
    print('Canonical property links:',counts,'ESA pair coverage:',paircounts)

if __name__=='__main__':
    p5_cno()
    p9_crosswalk()
    save_molecules()
