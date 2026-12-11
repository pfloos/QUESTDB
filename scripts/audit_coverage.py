"""Inventory QUESTDB's committed sources, v3 molecular data and published indexes.

Run after python website/build.py --with-workbooks.
Use --write to update the two deterministic coverage reports, or --check in CI.
An unresolved source or projection is an audit finding, not an inferred correction.
"""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "website"))
from molecular_data import (COLLECTIONS, NEUTRAL_COLLECTIONS, excitation_fields,
                            molecular_paths, normalized_molecule, state_transitions)
from molecular_v3 import measurement_counts
from workbooks import normalized, symmetry
from openpyxl.utils.cell import column_index_from_string, get_column_letter, range_boundaries

AUDIT = ROOT / 'data/audits'
TOL = 0.000510001
CELL = re.compile(r"([A-Z]+)(\d+)$")
NUMTEXT = re.compile(r"\s*(?:f\s*=|<r\^?2>\s*=|S\^2\s*=|[+-]?\d+\.\d+\(\d+\))", re.I)
META = {'Molecule','Size','Group','State','Spin','V/R','Type','Special ?','Method',
        'Method (all in RO)','Safe ? (~50 meV)','Corr. Method'}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(v):
    return type(v) in (int, float) and math.isfinite(v)


def same(a,b):
    return finite(a) and finite(b) and abs(a-b) <= TOL


def locator(source):
    if isinstance(source, dict) and all(k in source for k in ('path','sheet','cell')):
        return tuple(source[k] for k in ('path','sheet','cell'))
    return None


def sources(item):
    yield item.get('source', {})
    yield from item.get('additional_sources', [])
    if 'multireference_source' in item:
        yield item['multireference_source']


def walk(obj):
    if isinstance(obj, dict):
        yield obj
        for val in obj.values():
            yield from walk(val)
    elif isinstance(obj, list):
        for val in obj:
            yield from walk(val)


def properties(obj):
    return [v for v in walk(obj) if 'observable' in v and 'value' in v and 'method' in v]


def source_rows(site):
    """Actual input used by the JS website, independent of the Python projection."""
    proj=defaultdict(list); projected_cells=set(); conflict_cells=set()
    info={}
    for group in COLLECTIONS:
        index=read(site / f'data/v2/collections/{group}.json')
        path=site / f'data/v2/{group}-calculations.json'
        details=read(path) if path.exists() else {}
        for row in index['rows']:
            key=(group,row['stateId'])
            if group in NEUTRAL_COLLECTIONS:
                curated=[]
                for i,e in row['curatedCalculations']:
                    method,basis,_=index['levels'][i]
                    curated.append((method,basis,e))
                proj[key].extend(curated)
                proj[key].extend([('TBE','aug-cc-pVTZ',row.get('energy')),
                                  ('TBE','aug-cc-pVQZ',row.get('referenceQZ'))])
                existing={(m,b) for m,b,_ in curated}
                for result in details.get(row['stateId'],{}).get('calculations',[]):
                    if (result['method'],result['basis']) not in existing:
                        proj[key].append((result['method'],result['basis'],result['energy']))
                        source=result.get('source')
                        for s in source if isinstance(source,list) else [source]:
                            if loc:=locator(s): projected_cells.add((key,loc))
                for result in details.get(row['stateId'],{}).get('references',[]):
                    proj[key].append(('TBE',result['basis'],result['energy']))
                    source=result.get('source')
                    for s in source if isinstance(source,list) else [source]:
                        if loc:=locator(s): projected_cells.add((key,loc))
            else:
                proj[key].append((row['method'],row['basis'],row['energy']))
        info[group]={'rows':len(index['rows']),
                     'states':len({r['stateId'] for r in index['rows']}),
                     'additional_states':len(details),
                     'collection_publication_rows':dict(Counter(row.get('paper') or 'Unpublished' for row in index['rows'])),
                     'projected_finite_energies':sum(len([v for v in r if finite(v[2])]) for (g,_),r in proj.items() if g==group)}
    conflicts=read(site/'data/workbook-energy-conflicts.json')
    for entry in conflicts:
        key=(entry['collection'],entry['state_id'])
        for item in entry['measurements']:
            for src in sources(item):
                if loc:=locator(src): conflict_cells.add((key,loc))
    return proj,projected_cells,conflict_cells,info,conflicts


def molecular_inventory(site):
    proj,pcells,ccells,web,conflicts=source_rows(site)
    inv={}; linked=set(); linked_headers=set(); parents=set(); cas_links=set()
    master=defaultdict(list); master_measurements=defaultdict(list); projected_means=set(); unprojected=[]; flagged=[]
    raw_paths={}
    for path in molecular_paths(ROOT):
        raw=read(path); doc=normalized_molecule(raw); group=doc['collection']
        rel=path.relative_to(ROOT).as_posix()
        raw_paths[rel]=digest(path)
        g=inv.setdefault(group,dict(files=0,states=0,transitions=0,measurements=0,source_occurrences=0,
                                   process=Counter(),observables=Counter(),methods=Counter(),bases=Counter(),
                                   method_basis=Counter(),settings_profiles=set(),energy_disposition=Counter(),role_counts=Counter()))
        g['files']+=1;g['states']+=len(doc['states']);g['transitions']+=len(doc['transitions'])
        for k,v in measurement_counts(raw).items():g[k]+=v
        for t in doc['transitions']:g['process'][t['process']]+=1
        measurements=[]
        for state in doc['states']:
            for p in state['properties']:measurements.append((state['id'],'state_property',p))
        for state,t in state_transitions(doc):
            sid=t['id']
            if group in NEUTRAL_COLLECTIONS:
                fields=excitation_fields(doc,state,t)
                key=(group,normalized(fields['Molecule']),symmetry(fields['State']),fields['Spin'])
                master[key].append((sid,fields))
                master_measurements[sid].extend(t['references']+t['results']+state['properties']+t['properties'])
            for role,items in [('reference',t['references']),('calculation',t['results']),('transition_property',t['properties'])]:
                for item in items:measurements.append((sid,role,item))
                components=defaultdict(lambda:defaultdict(list))
                for item in items:
                    if item.get('component') not in ('1','2') or not finite(item.get('value')):continue
                    compkey=(sid,role,item['method'],item['basis'],json.dumps(item.get('settings',{}),sort_keys=True))
                    components[compkey][item['component']].append(item['value'])
                for compkey,parts in components.items():
                    if set(parts)!= {'1','2'} or any(max(v)-min(v)>TOL for v in parts.values()):continue
                    mean=(parts['1'][0]+parts['2'][0])/2
                    _,_,m,b,_=compkey
                    if any(a==m and z==b and same(mean,e) for a,z,e in proj[(group,sid)]):projected_means.add(compkey)
        for sid,role,item in measurements:
            g['role_counts'][role]+=1;g['observables'][item['observable']]+=1
            g['methods'][str(item.get('method'))]+=1;g['bases'][str(item.get('basis'))]+=1
            g['method_basis'][json.dumps([item.get('method'),item.get('basis')],ensure_ascii=False)]+=1
            if item.get('settings'):g['settings_profiles'].add(json.dumps(item['settings'],sort_keys=True,ensure_ascii=False))
            locs=[]
            for src in sources(item):
                if loc:=locator(src):
                    linked.add(loc);locs.append(loc)
                    if src.get('method_header_cell'):linked_headers.add((loc[0],loc[1],src['method_header_cell']))
                    parents.update((loc[0],loc[1],c) for c in src.get('parent_cells',[]))
                if '/cas/docx/' in src.get('path','') and all(k in src for k in ('table','row','column')):
                    cas_links.add((src['path'],src['table'],src['row'],src['column'],src.get('source_variant',1)))
                for k in ('software','software_label','method_header'):
                    if 'columbus' in str(src.get(k,'')).casefold():
                        flagged.append(dict(file=rel,state_id=sid,role=role,field=k,value=src[k],source=src))
            if 'columbus' in str(item.get('method','')).casefold():
                flagged.append(dict(file=rel,state_id=sid,role=role,field='method',value=item['method'],source=item.get('source')))
            if role not in ('reference','calculation') or item['observable']!='energy':continue
            value=item['value'];m=item['method'];b=item['basis'];key=(group,sid)
            settings=item.get('settings',{});methods={m}
            if 'frozen_core_orbitals' in settings:methods.add(f"{m} [{settings['frozen_core_orbitals']} frozen core orbitals]")
            if not finite(value): status='non_numeric_or_missing'
            elif not b: status='unresolved_basis'
            elif item.get('multireference_variant'): status='linked_multireference_source_variant'
            elif any(a in methods and z==b and same(value,e) for a,z,e in proj[key]):status='projected_value'
            elif item.get('component') in ('1','2') and (sid,role,m,b,json.dumps(settings,sort_keys=True)) in projected_means:
                status='represented_by_verified_component_mean'
            elif any((key,l) in pcells for l in locs):status='represented_by_component_mean_or_source_projection'
            elif any((key,l) in ccells for l in locs):status='withheld_reviewed_conflict'
            elif m=='NEVPT2' and doc['molecule_id']=='CuCl' and any(a=='PC-NEVPT2' and z==b and same(value,e) for a,z,e in proj[key]):
                status='verified_method_alias'
            else:
                status='not_projected_review'
                unprojected.append(dict(collection=group,molecule=doc['molecule_id'],state_id=sid,role=role,
                                        method=m,basis=b,value=value,source=item['source'],settings=settings,
                                        same_level_visible=any(a in methods and z==b for a,z,_ in proj[key])))
            g['energy_disposition'][status]+=1
    for group,g in inv.items():
        g['distinct_settings_profiles']=len(g.pop('settings_profiles'))
        g['website']=web[group]
    return inv,master,master_measurements,linked,linked_headers,parents,cas_links,unprojected,flagged,raw_paths,conflicts


def archived_diagnostic(path, sheet, coordinate, cell, cells):
    """Classify only source-explicit diagnostics or arithmetically verified copies."""
    if not path.endswith("QUEST-Main.xlsx"):
        return None
    col, row = CELL.fullmatch(coordinate).groups()
    val = cell.get("value")
    def value(ref):
        return cells.get(ref, {}).get("value")
    def r2(ref):
        v = value(ref)
        if isinstance(v, str):
            m = re.fullmatch(r"<r\^?2>\s*=\s*([+-]?\d+(?:\.\d+)?)", v.strip())
            if m:
                return float(m[1])
    if r2(coordinate) is not None:
        return dict(kind="printed_spatial_extent", scope="source-labelled spatial extent, not excitation energy")
    if sheet in ("Cyclopropene", "Cyclopropenone", "Cyclopropenethione"):
        left, delta = ("X", "Y") if sheet == "Cyclopropene" else ("T", "U")
        if col == delta and finite(val):
            gs, es = r2(left+"1"), r2(left+row)
            if gs is not None and es is not None and same(val, es-gs):
                return dict(kind="verified_spatial_extent_difference", inputs=[left+"1",left+row],
                            scope="excited-state minus ground-state spatial extent; not excitation energy")
            if sheet == "Cyclopropene" and coordinate == "Y5" and gs == 132 and es == 138 and val == 5:
                return dict(kind="reported_spatial_extent_difference_review", inputs=[left+"1",left+row],
                            difference_from_printed_inputs=es-gs,
                            scope="listed difference 5; the displayed rounded spatial extents give 6. Preserve the original; unrounded extent values unavailable.")
    if sheet in ("Chlorobenzene", "Quinoxaline"):
        formula = cell.get("formula")
        operands = ([f"H{row}", f"F{row}"] if sheet=="Chlorobenzene" else
                    [f"Q{row}", f"F{row}", f"P{row}"])
        expected_formula = ("="+operands[0]+"-"+operands[1] if len(operands)==2 else
                            "="+operands[0]+"+"+operands[1]+"-"+operands[2])
        vals=[value(a) for a in operands]
        if formula==expected_formula and all(finite(a) for a in vals):
            expected = vals[0]-vals[1] if len(vals)==2 else vals[0]+vals[1]-vals[2]
            if same(val,expected):
                return dict(kind="verified_derived_workbook_formula", inputs=operands,
                            scope="verified arithmetic on other source cells; not an independent calculation")
    return None


def workbook_inventory(site,master,master_measurements,linked,headers,parents):
    report=read(site/'data/workbook-reconciliation.json')
    assigned=set(); excluded=set()
    for r in report['assignments']:
        for src in r['sources']+r.get('benchmark_sources',[]):
            assigned.add((src['path'],src['sheet'],src['row']))
    for src in report['excluded_rows']:excluded.add((src['path'],src['sheet'],src['row']))
    sheets=[]; gaps=[]; master_diffs=[]; unmatched=[]; master_counts=Counter(); seen=set()
    master_ids=defaultdict(set); scf_blocks=[]; diagnostics=[]
    with ZipFile(site/'data/QUESTDB-workbook-cells.zip') as archive:
        for name in sorted(archive.namelist()):
            d=json.loads(archive.read(name));path=d['path'];sheet=d['sheet'];cells=d['cells']
            counts=Counter()
            scf_cells=set()
            if path.endswith('QUEST-TM.xlsx'):
                for coordinate,cell in cells.items():
                    if cell.get('value') not in ('SCF energies','ROHF energies'):continue
                    column,row=CELL.fullmatch(coordinate).groups();col_index=column_index_from_string(column);row=int(row)
                    for r in range(row+1,row+3):
                        basis=cells.get(f'{column}{r}',{}).get('value')
                        if not isinstance(basis,str) or not re.fullmatch(r'AV[DT]Z',basis):continue
                        for col in range(col_index+1,col_index+8):
                            software=cells.get(f'{get_column_letter(col)}{row}',{}).get('value')
                            if not isinstance(software,str) or software not in ('Cfour','MRCC','Psi4'):break
                            coord=f'{get_column_letter(col)}{r}';value=cells.get(coord,{}).get('value')
                            if finite(value):
                                scf_cells.add(coord)
                                scf_blocks.append(dict(path=path,sheet=sheet,cell=coord,source_basis=basis,
                                    software=software,value=value,source_label=cell['value'],scope='absolute SCF energy, not excitation; source unit not explicitly printed'))
            for coordinate,cell in cells.items():
                loc=(path,sheet,coordinate);seen.add(loc)
                col,row=CELL.fullmatch(coordinate).groups();row=int(row)
                value=cell.get('value');numeric=finite(value) or bool(isinstance(value,str) and NUMTEXT.match(value)) or ('formula' in cell and value is None)
                if loc in linked: status='molecular_measurement'
                elif loc in parents:status='derived_measurement_input'
                elif loc in headers:status='method_header'
                elif coordinate in scf_cells:status='absolute_scf_energy_archive_only'
                elif (path,sheet,row) in excluded:status='documented_exclusion_row'
                elif path.endswith('QUEST-All.xlsx'):status='master_summary_cell'
                elif (path,sheet,row) in assigned and numeric:
                    classification=archived_diagnostic(path,sheet,coordinate,cell,cells)
                    if classification:
                        status=classification['kind']
                        diagnostics.append(dict(path=path,sheet=sheet,cell=coordinate,value=value,formula=cell.get('formula'),**classification))
                        counts[status]+=1
                        continue
                    status='assigned_row_unlinked_numeric_review'
                    header_candidates=[dict(cell=f'{col}{n}',value=cells[f'{col}{n}']['value']) for n in range(1,row)
                                       if f'{col}{n}' in cells and isinstance(cells[f'{col}{n}'].get('value'),str)
                                       and n<=4]
                    gaps.append(dict(path=path,sheet=sheet,cell=coordinate,value=value,formula=cell.get('formula'),
                                     header_candidates=header_candidates))
                elif numeric:status='archive_only_numeric_or_formula'
                else:status='archive_only_text_or_metadata'
                counts[status]+=1
                if 'formula' in cell and value is None:counts['formula_without_cached_value']+=1
            sheets.append(dict(path=path,sheet=sheet,populated_cells=len(cells),**dict(counts)))
            if not path.endswith('QUEST-All.xlsx') or sheet not in NEUTRAL_COLLECTIONS:continue
            hdr={CELL.fullmatch(c).group(1):v['value'] for c,v in cells.items() if CELL.fullmatch(c).group(2)=='2'}
            ordered=sorted(hdr,key=column_index_from_string)
            primary={}
            first_headers={}
            for col in ordered:
                v=hdr[col]
                if not isinstance(v,str) or not v.strip():continue
                first_headers.setdefault(v,col)
                if v in ('Molecule','State','Spin','TBE/AVTZ'):primary.setdefault(v,col)
            if set(primary)!={'Molecule','State','Spin','TBE/AVTZ'}:continue
            rows=sorted({int(CELL.fullmatch(c).group(2)) for c in cells if int(CELL.fullmatch(c).group(2))>=3})
            # Master molecule names are merged vertically over multiple transitions.
            # Resolve documented merges and corroborate explicit numbered continuations.
            mol_col=column_index_from_string(primary['Molecule'])
            merged_molecules={}
            for region in d['merged_ranges']:
                mincol,minrow,maxcol,maxrow=range_boundaries(region)
                if mincol==maxcol==mol_col and maxrow>minrow:
                    name=cells.get(f'{primary["Molecule"]}{minrow}',{}).get('value')
                    for rr in range(minrow,maxrow+1):merged_molecules[rr]=name
            previous_name=None;previous_number=None
            for row in rows:
                val=lambda col:cells.get(f'{col}{row}',{}).get('value')
                mol,label,spin,anchor=(val(primary[k]) for k in ('Molecule','State','Spin','TBE/AVTZ'))
                number=val('A')
                if not finite(number) or not isinstance(label,str) or spin not in (1,2,3,4,5):
                    previous_name=None;previous_number=None;continue
                if mol is None:mol=merged_molecules.get(row)
                inherited=False
                if mol is None and previous_name is not None and number==previous_number+1:
                    # The master leaves subsequent molecule-name cells blank.
                    # Continue a numbered block only with independent state, spin and TBE evidence.
                    mol=previous_name;inherited=True
                if not isinstance(mol,str):continue
                previous_name=mol;previous_number=number
                key=(sheet,normalized(mol),symmetry(label),spin)
                candidates=master.get(key,[])
                exact=[(sid,f) for sid,f in candidates if same(f.get('TBE/AVTZ'),anchor)]
                options=exact if exact or inherited else candidates
                if len(options)!=1:
                    unmatched.append(dict(sheet=sheet,row=row,molecule=mol,state=label,spin=spin,tbe=anchor,
                                          candidates=[sid for sid,_ in options]))
                    master_counts['unmatched_rows']+=1;continue
                sid,fields=options[0];master_counts['mapped_rows']+=1
                master_ids[sheet].add(sid)
                for col,field in hdr.items():
                    if not isinstance(field,str) or not field.strip() or field in META:continue
                    value=val(col)
                    if not finite(value):continue
                    expected=fields.get(field)
                    if col!=first_headers[field]:
                        # The master CHROM sheet also repeats headings over signed/absolute
                        # error formula blocks. Verify the printed formula against its
                        # cached source operands rather than treating it as a calculation.
                        formula=cells[f'{col}{row}'].get('formula','')
                        sub=re.search(r',\$?([A-Z]+)\$?(\d+)-\$?([A-Z]+)\$?(\d+),""\)$',formula)
                        absolute=re.search(r',ABS\(\$?([A-Z]+)\$?(\d+)\),""\)$',formula)
                        derived=None
                        if sub:
                            ca,ra,cb,rb=sub.groups()
                            va=cells.get(ca+ra,{}).get('value');vb=cells.get(cb+rb,{}).get('value')
                            if finite(va) and finite(vb):derived=va-vb
                        elif absolute:
                            ca,ra=absolute.groups();va=cells.get(ca+ra,{}).get('value')
                            if finite(va):derived=abs(va)
                        if sub or absolute:
                            if same(value,derived):
                                master_counts['verified_derived_error_cell']+=1;continue
                            kind='derived_error_cache_review'
                        else:
                            candidates=[r for r in master_measurements[sid]
                                        if r.get('method')==field and same(r.get('value'),value)]
                            if candidates:
                                master_counts['repeated_header_value_present_in_molecular_sources']+=1;continue
                            # The second CHROM block uses the same short header for TDA.
                            # Require the explicitly TDA-labelled source measurement, not
                            # just the position of the column or a similar numerical value.
                            alias={'CAM-BLYP':'CAM-B3LYP','RSH-0DH':'RSX-0DH'}.get(field,field)
                            tda=[r for r in master_measurements[sid] if r.get('method')=='TDA-'+alias
                                 and r.get('basis')=='aug-cc-pVTZ' and same(r.get('value'),value)
                                 and r.get('source',{}).get('table_block') in ('AVTZ/TDA','AVTZ/BSE')]
                            if tda:
                                status='repeated_header_verified_tda_alias' if alias!=field else 'repeated_header_verified_tda_value'
                                master_counts[status]+=1;continue
                            kind='repeated_header_scope_review'
                    elif same(value,expected):
                        master_counts['matching_numeric_cells']+=1
                        continue
                    else:
                        kind='differing_curated_value' if finite(expected) else 'no_curated_field'
                    master_counts[kind]+=1
                    master_diffs.append(dict(sheet=sheet,cell=f'{col}{row}',state_id=sid,molecule=mol,state=label,
                                             field=field,source_value=value,curated_value=expected,status=kind,
                                             formula=cells[f'{col}{row}'].get('formula')))
    dangling=sorted(linked-seen)
    expected=defaultdict(set)
    for key,options in master.items():
        expected[key[0]].update(sid for sid,_ in options)
    coverage={g:dict(expected=len(ids),matched=len(master_ids[g]),not_matched=sorted(ids-master_ids[g]))
              for g,ids in expected.items()}
    return dict(reconciliation=report['counts'],unresolved_basis_headers=report['unresolved_basis_headers'],
                exclusions=report['excluded_rows'],sheets=sheets,source_cell_links_not_in_archive=dangling,
                assigned_row_unlinked_numeric=gaps,absolute_scf_energies_archive_only=scf_blocks,archived_diagnostics=diagnostics,
                master_comparison=dict(counts=master_counts,coverage=coverage,unmatched_rows=unmatched,
                                                                        review_cells=master_diffs))


def table_cell_status(c):
    if c is None or c=='' or c in ('–','—','-'):return 'blank'
    if isinstance(c,dict):
        if 'same_as' in c:return 'shared_source_value'
        if 'value' in c or 'printed_value' in c:return 'value_with_metadata'
        return 'annotated_cell'
    return 'printed_value'


def property_inventory(site):
    root=ROOT/'data/properties'; selector=re.search(r'<select id="property-dataset">(.*?)</select>',
        (ROOT/'website/index.html').read_text(),re.S).group(1)
    interactive=set(re.findall(r'<option value="([^"]+)"',selector))
    registered=read(root/'sources.json')['datasets']
    regfiles={p for d in registered for p in d.get('data_files',[d.get('data_file')]) if p}
    files={}; flagged=[]; collisions=[]
    for path in sorted(root.glob('*.json')):
        name=path.stem;rel=path.relative_to(ROOT).as_posix();d=read(path)
        target=site/'data/v2'/path.name
        measure=properties(d);tables=defaultdict(Counter)
        obs=Counter();levels=Counter()
        for item in measure:
            src=item.get('source',{})
            table=str(src.get('table','not_table_labelled')) if isinstance(src,dict) else 'not_table_labelled'
            status='numeric' if finite(item['value']) else 'null_or_non_numeric'
            tables[table][status]+=1;obs[str(item['observable'])]+=1
            levels[json.dumps([item['method'],item.get('basis'),item['observable']],ensure_ascii=False)]+=1
        explicit=d.get('tables',[])
        if not explicit and 'rows' in d:explicit=[d]
        for tab in explicit:
            label=tab.get('table',tab.get('source',{}).get('table','unlabelled') if isinstance(tab.get('source'),dict) else 'unlabelled')
            key=str(label)+('/part'+str(tab['part']) if 'part' in tab else '')
            for row in tab.get('rows',[])+[tab[k] for k in ('tbe','cbs') if k in tab]:
                for x in row.get('values',row.get('cells',[])):
                    tables[key][table_cell_status(x)]+=1
        excluded={str(t.get('table')):len(t.get('rows',[])) for t in d.get('exclusions',[])}
        for obj in walk(d):
            for key in ('method','software','software_label'):
                if 'columbus' in str(obj.get(key,'')).casefold():flagged.append(dict(file=rel,field=key,value=obj[key]))
        if name=='sources':publication='source_registry'
        elif name in interactive:publication='selectable'
        elif target.exists():publication='download_or_auxiliary_asset'
        elif name=='properties-2021-water-s18':publication='merged_into_primary_publication'
        else:publication='not_published_review'
        files[name]=dict(path=rel,sha256=digest(path),registered=rel in regfiles,publication=publication,
                         published_exact=target.exists() and digest(target)==digest(path),tables={k:dict(v) for k,v in tables.items()},
                         measurements=len(measure),numeric_measurements=sum(finite(x['value']) for x in measure),
                         observables=obs,method_basis_observable=levels,geometries=len(d.get('geometries',[])),exclusion_rows=excluded)
        if name in interactive:
            assert target.exists(),f'Missing selectable property file {name}'
            pub=read(target)
            recs=pub.get('records',pub.get('transitions'))
            if recs is None:
                recs=[]
                for m in pub['molecules']:
                    recs.extend(dict(id=s['id'],results=s['properties']) for s in m['states'])
                    recs.extend(m['transitions'])
            for rec in recs:
                groups=defaultdict(list)
                for item in rec['results']:
                    if finite(item['value']):
                        k=(item['method'],item.get('basis'),item['observable'],item.get('gauge'),item.get('settings',{}).get('orbital_response'))
                        groups[k].append(item)
                for k,items in groups.items():
                    if len(items)>1:
                        collisions.append(dict(dataset=name,record_id=rec['id'],level=k,values=[x['value'] for x in items],
                                               sources=[x.get('source') for x in items]))
            files[name]['published_measurements']=len(properties(pub))
            files[name]['published_additional_citations']=sum(len(r.get('additional_sources',[])) for rec in recs for r in rec['results'])
            files[name]['published_reported_alternatives']=sum(len(r.get('reported_alternatives',[])) for rec in recs for r in rec['results'])
    missing_registered=sorted(regfiles-{p.relative_to(ROOT).as_posix() for p in root.glob('*.json')})
    actual=set(interactive)-files.keys()
    assert not actual and not missing_registered,(actual,missing_registered)
    return dict(registered_sources=registered,files=files,selectable=sorted(interactive),
                selector_collisions_review=collisions,explicit_columbus_flags=flagged)


def mr_inventory(site,links):
    output=[]
    directory=ROOT/'data/cas/docx'
    with ZipFile(site/'data/v2/QUESTDB-multireference.zip') as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith('.json'):continue
            d=json.loads(archive.read(name));p=d['source']['path'];tables=[]
            for n,t in enumerate(d['tables'],1):
                count=Counter()
                for row in t['rows']:
                    count['assigned_rows' if row.get('transition_id') else 'unassigned_rows']+=1
                    for j,cell in enumerate(row['energies'],4):
                        for v,item in enumerate(cell,1):
                            if finite(item.get('value')):
                                count['numeric_variants']+=1
                                if (p,n,row['row'],j,v) in links: count['linked_molecular_variants']+=1
                                elif row.get('transition_id'): raise ValueError(f'Assigned MR row lacks source locator: {p} {n} {row["row"]} {j} {v}')
                            else:count['non_numeric_source_entries']+=1
                tables.append(dict(table=n,basis=t['basis'],rows=len(t['rows']),**dict(count)))
            output.append(dict(path=p,sha256=digest(ROOT/p),tables=tables))
    expected={p.relative_to(ROOT).as_posix() for p in directory.glob('*_mrpt.docx')}
    assert {d['path'] for d in output}==expected
    published=set()
    for group in NEUTRAL_COLLECTIONS:
        p=site/f'data/v2/{group}-calculations.json'
        if p.exists():
            for state in read(p).values():
                for entry in state.get('multireference', []):
                    src=entry['source']
                    published.add((src['path'],src['table'],src['row'],src['column'],src.get('source_variant',1)))
    if published!=links:
        raise ValueError(f'Multireference state-detail coverage differs from molecular locators: {len(links-published)} missing, {len(published-links)} extra')
    return dict(documents=output,published_source_variants=len(published),legacy_parsed_json=[p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'data/cas/json').glob('*.json'))])


def source_scope():
    # These dispositions summarize the reviewed registered source documents.
    # Unavailable/untranscribed external tables are not claimed to be checked.
    return [
        dict(source='Sarkar et al. 2021',doi='10.1021/acs.jctc.0c01228',imported='S1–S12, S14–S16, S18–S22 (group calculations); 18 geometries',
             other='S13 and S17 statistical summaries audited; third-party and experimental comparisons excluded. Two disputed S20 values preserved outside primary comparisons.'),
        dict(source='Širůček et al. corrected ESA',doi='10.1021/acs.jctc.6c00505.s001',imported='S1–S38 and S49–S64; 30 geometries',
             other='S39–S48 and other statistical summary material not imported as raw independent calculations; verify summary scope against full supplement in future source review.'),
        dict(source='Damour et al. 2023',doi='10.1021/acs.jctc.2c01111',imported='I–XI; 11 geometries and HF energies',
             other='All 41 source state/transition records linked; preserve extrapolation uncertainty.'),
        dict(source='Chrayteh et al. 2021',doi='10.1021/acs.jctc.0c01111',imported='Main Tables 1–12 group rows; SI S1–S7 and 22 geometries',
             other='Literature and experimental comparison rows excluded; flagged CBS disagreements retained.'),
        dict(source='Naim et al. corrected TPA',doi='10.1021/acs.jctc.6c01763.s001',imported='Main 1, 2, 4; corrected SI S1–S7; 25 geometries',
             other='Main Tables 3, 5 and 6 report derived error statistics, not independent energies or strengths (verified against the final article, https://hal.science/hal-05221765/document). S8–S10 comparison reconstruction; S11 onward remain in the original supplement.'),
    ]


def auxiliary_inventory(site, master):
    registry=read(ROOT/'geometries/registry.json')
    assert read(site/'data/geometry-registry.json')==registry
    geometry_sources=sorted({v['xyz'] for v in registry['geometries'].values()} |
                            {v['benchmarkXyz'] for v in registry['chargedBenchmarks'].values()})
    for path in geometry_sources: assert (ROOT/path).is_file(),path
    packs=[]
    manifest=read(site/'data/manifest.json')
    for pack in manifest['benchmarkPacks']:
        with ZipFile(site/pack['file']) as archive:
            rows=list(csv.DictReader(archive.read('reference.csv').decode().splitlines()))
            assert len(rows)==pack['count']
            assert all(row['geometry'] in archive.namelist() for row in rows)
            assert len({row['state_id'] for row in rows})==len(rows)
            packs.append({k:v for k,v in pack.items() if k!='file'})
    charged=[]
    for path in sorted((ROOT/'charged').rglob('*.csv')):
        with path.open(newline='') as stream: rows=list(csv.reader(stream))
        charged.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),rows=max(0,len(rows)-1),headers=rows[0] if rows else []))
    diet=[]
    for path in sorted((ROOT/'data/diet').glob('*.json')):
        data=read(path); c=Counter(); review=[]
        if not isinstance(data,list):continue
        for r in data:
            key=('MAIN',normalized(r.get('Molecule')),symmetry(r.get('State')),r.get('Spin'))
            options=master.get(key,[])
            exact=[(sid,f) for sid,f in options if same(f.get('TBE/AVTZ'),r.get('TBE/AVTZ'))]
            if len(exact)!=1:
                c['unresolved_or_changed_reference']+=1
                review.append(dict(molecule=r.get('Molecule'),state=r.get('State'),reference=r.get('TBE/AVTZ'),candidates=[sid for sid,_ in options]))
                continue
            sid,f=exact[0];c['matching_state_reference']+=1
            diffs=[{'field':k,'source':v,'curated':f.get(k)} for k,v in r.items()
                   if k not in META and finite(v) and not same(v,f.get(k))]
            if diffs:
                c['state_with_other_value_difference']+=1
                review.append(dict(state_id=sid,molecule=r.get('Molecule'),state=r.get('State'),differences=diffs))
        diet.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),rows=len(data),counts=c,review=review))
    return dict(geometry_registry=dict(canonical=len(registry['geometries']),source_xyz=len(geometry_sources),
                                       charged_mappings=len(registry['chargedBenchmarks']),pending_species=registry.get('pendingSpecies',{}),
                                       sha256=digest(ROOT/'geometries/registry.json')),
                benchmark_packs=packs,charged_csv_sources=charged,historical_diet_subsets=diet,
                workbook_sha256={p.name:digest(p) for p in sorted((ROOT/'data/xlsx').glob('*.xlsx'))})


def make_report(site):
    inv,master,master_measurements,linked,headers,parents,caslinks,gaps,flags,hashes,conflicts=molecular_inventory(site)
    books=workbook_inventory(site,master,master_measurements,linked,headers,parents)
    props=property_inventory(site)
    mr=mr_inventory(site,caslinks)
    cross=read(AUDIT/'property-state-crosswalk.json')
    pairs=read(AUDIT/'property-esa-pair-crosswalk.json')
    return dict(schema_version=1,scope='Committed repository and registered sources; a reproducible inventory, not an independent exhaustive literature search.',
                collections=inv,molecular_sha256=hashes,workbooks=books,energy_projection_review=gaps,
                explicit_columbus_flags=flags,workbook_energy_conflicts=len(conflicts),properties=props,multireference=mr,
                canonical_property_links=cross['counts'],esa_pair_links=pairs['counts'],source_publication_scope=source_scope(),
                auxiliary=auxiliary_inventory(site,master))


def markdown(d):
    total=lambda k:sum(v[k] for v in d['collections'].values())
    w=d['workbooks'];p=d['properties'];mr=d['multireference'];m=w['master_comparison']['counts']
    lines=['# QUESTDB P10 coverage inventory','',
           'Generated by `python -P scripts/audit_coverage.py --write` after a full workbook website build. '
           'The [machine-readable inventory](coverage-inventory.json) contains cell locators, source-file hashes, method/basis/observable counters, and review lists.',
           '', 'Scope: committed repository and registered publications. A source that is archived but not selectable is not missing; a printed discrepancy is not automatically an error. External literature beyond the registered sources and untranscribed summary tables is not independently exhausted.',
           '', '## Molecular and website coverage','',
           '| Collection | Files | States | Transitions | v3 measurement rows | Original source occurrences | Website finite energy projections |','|---|---:|---:|---:|---:|---:|---:|']
    for g,c in d['collections'].items():
        lines.append(f"| {g} | {c['files']} | {c['states']} | {c['transitions']} | {c['measurements']} | {c['source_occurrences']} | {c['website']['projected_finite_energies']} |")
    lines.append(f"| **Total** | **{total('files')}** | **{total('states')}** | **{total('transitions')}** | **{total('measurements')}** | **{total('source_occurrences')}** | **{sum(c['website']['projected_finite_energies'] for c in d['collections'].values())}** |")
    dispositions=Counter()
    for c in d['collections'].values():dispositions.update(c['energy_disposition'])
    lines+=['','Energy dispositions count expanded original source occurrences (not unique projections).','', '| Disposition | Count |','|---|---:|']
    for k,v in sorted(dispositions.items()):lines.append(f"| {k.replace('_',' ')} | {v} |")
    lines+=['','## Workbook coverage','',f"- {len(w['sheets'])} sheets / {sum(s['populated_cells'] for s in w['sheets']):,} populated source cells archived.",
            f"- {w['reconciliation']['linked_states']:,} canonical transitions linked to workbook rows; {w['reconciliation']['linked_benchmark_rows']:,} benchmark rows.",
            f"- {len(w['unresolved_basis_headers'])} unresolved basis headers; {len(w['exclusions'])} explicitly excluded primary rows.",
            f"- {len(w['source_cell_links_not_in_archive'])} molecular workbook locators not present in the cell archive.",
            f"- {len(w['absolute_scf_energies_archive_only'])} absolute SCF values explicitly separated from excitation energies; preserved in the workbook archive.",
            f"- {len(w['archived_diagnostics']):,} spatial extents, spatial-extent differences and independently checked derived formulas classified separately; source cells preserved. One Cyclopropene reported difference is 5 vs 6 from printed rounded inputs and remains flagged.",
            f"- {len(w['assigned_row_unlinked_numeric']):,} numeric/cached-numeric formula or explicitly numeric diagnostic cells on assigned subset rows still need direct measurement or source classification.",
            f"- {d['workbook_energy_conflicts']:,} consistency report entries retained with source values.",
            '', 'Master workbook comparison (only uniquely identified molecular rows with a finite TBE; numeric scientific cells, tolerance 0.00051 in source units; repeated headers are separate review candidates):','']
    for k,v in sorted(m.items()):lines.append(f"- {k.replace('_',' ')}: {v:,}.")
    differences=Counter(x['molecule'] for x in w['master_comparison']['review_cells'] if x['status']=='differing_curated_value')
    if not differences:
        lines.append('- No differing curated values in the first master measurement block. The 31 reviewed corrections are preserved in [the correction ledger](p10b-master-corrections.json).')
    if differences:
        lines.append('- First-block differing values by molecule: '+', '.join(f'{name} ({count})' for name,count in sorted(differences.items()))+'.')
    for g,c in sorted(w['master_comparison']['coverage'].items()):
        lines.append(f"- {g}: {c['matched']}/{c['expected']} distinct canonical transition references matched to master rows.")
    lines+=['','## Property source inventory','', '| Source file | Publication | Direct measurement objects | Tables or parts | Geometries |','|---|---|---:|---:|---:|']
    for n,f in p['files'].items():
        lines.append(f"| {n} | {f['publication'].replace('_',' ')} | {f['measurements']} | {len(f['tables'])} | {f['geometries']} |")
    lines+=['', 'Direct measurement-object counts exclude flat table cells; the JSON contains independent table/part counters for printed values, shared values, blanks and metadata. Published transformed copies may consolidate duplicate values or omit verified symmetry-forbidden zeros.',
            '',f"- {len(p['selectable'])} selectable property datasets.",
            f"- {len(p['selector_collisions_review'])} remaining repeated record/method/basis/observable/gauge/response selector keys to review.",
            '- ESA S38: 14 exactly repeated measurements consolidated with both citations; two printed alternatives (0.000 vs 0.001 and 0.000 vs −0.001) preserved in the publication source column without counting them twice in statistics.',
            f"- {len(d['explicit_columbus_flags'])+len(p['explicit_columbus_flags'])} explicit Columbus method/software flags found in the structured scans; this is not a proof of author affiliation.",
            '', '## Multireference archives','']
    tables=[t for doc in mr['documents'] for t in doc['tables']]
    lines += [f"- {len(mr['documents'])} source DOCX files, {len(tables)} tables; {sum(t.get('numeric_variants',0) for t in tables):,} numeric source variants, including {sum(t.get('linked_molecular_variants',0) for t in tables):,} directly linked by source locator.",
              '- All matched rows have their numerical variants linked. Source-only variants are displayed in state details, separately from primary benchmark energies.',
              '- Unassigned rows remain available as original source tables, not inferred canonical measurements. See [the row crosswalk](multireference-crosswalk.json).',
              '', '## Publication scope and outstanding source review','']
    for s in d['source_publication_scope']:lines.append(f"- [{s['source']}](https://doi.org/{s['doi']}): {s['imported']}. {s['other']}")
    aux=d['auxiliary'];ge=aux['geometry_registry']
    lines+=['','## Geometries, benchmark packs and historical subsets','',
            f"- {ge['canonical']} canonical geometries; {ge['source_xyz']} source XYZ files; {ge['charged_mappings']} charged assignments; {len(ge['pending_species'])} pending geometry species.",
            f"- {len(aux['benchmark_packs'])} benchmark packs checked for reference rows, unique state IDs and included XYZ files.",
            f"- {len(aux['charged_csv_sources'])} charged-data provenance/correction CSV files inventoried."]
    for row in aux['historical_diet_subsets']:
        lines.append(f"- {row['path']}: {row['rows']} rows, {row['counts'].get('matching_state_reference',0)} state/reference matches and {row['counts'].get('unresolved_or_changed_reference',0)} pending match/reference review.")
    lines+=['','## Next review queues','',
            '1. Resolve unprojected finite energies, assigned-row unlinked cells, and master-sheet disagreements by source evidence. Check the printed basis and method settings before adding any new values.',
            '2. Resolve remaining P5 and P9 assignments; archive unmatched and excluded values without changing source data.',
            '3. Keep only calculations from Loos/Jacquemin collaborations; exclude independent literature/experimental comparison values and Columbus calculations. Do not infer authorship from the software name.',
            '4. Check the registered source scope against the full published articles and supplements where source tables are unavailable in the repository.',
            '','The inventory is deliberately deterministic and checked by CI; regenerate it when scientific inputs or data projection change.','']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site',type=Path,default=ROOT/'site')
    act=parser.add_mutually_exclusive_group(required=True)
    act.add_argument('--write',action='store_true')
    act.add_argument('--check',action='store_true')
    args=parser.parse_args()
    data=make_report(args.site)
    payloads={AUDIT/'coverage-inventory.json':json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True)+'\n',
              AUDIT/'coverage-inventory.md':markdown(data)}
    for path,value in payloads.items():
        if args.write:path.write_text(value,encoding='utf8')
        elif not path.exists() or path.read_text(encoding='utf8')!=value:raise ValueError(f'Stale inventory: {path}; regenerate with --write')
    print(markdown(data))

if __name__=='__main__': main()
