"""Import primary 2021 property benchmark tables with explicit conventions.

Usage: python -P scripts/import_properties_2021.py ct0c01228_si_001.pdf
Tables S7, S9, S10–S12, S14–S15 and all 18 original source geometries.
Requires PyMuPDF. No source-specific orbital/gauge distinctions are merged.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'website'))
from geometry_matching import annotate_geometries
# Load the sibling parser by path; keep scripts/statistics.py off sys.path.
import importlib.util
_spec = importlib.util.spec_from_file_location("esa_parser", ROOT / "scripts/import_esa_properties.py")
_esa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_esa)
NUMBER, spatial_rows = _esa.NUMBER, _esa.spatial_rows

NAMES = ['BF','BH','CO','CF2','Cyclopropene','Diazirine','Diazomethane','Dinitrogen','Ethylene',
         'Formaldehyde','HCF','Hydrogen chloride','Hydrogen sulfide','Ketene','Nitroxyl','Silylidene',
         'Thioformaldehyde','Water']
GAUGES = ['length','velocity','mixed']
FUNCTIONALS = ['B3LYP','PBE0','M06-2X','CAM-B3LYP','ωB97X-D']


def normalize(text):
    return unicodedata.normalize('NFKC', text).replace('HCl','Hydrogen chloride').replace('∆','Δ').replace('−','-').replace('”','″')


def columns():
    pair = lambda method: [(method,None,'unrelaxed'),(method,None,'relaxed')]
    gauges = lambda method: [(method,g,None) for g in GAUGES]
    tbe = [('TBE',None,None)]
    fref = [('TBE','length',None)]
    dft = [('TDDFT/'+f,None,None) for f in FUNCTIONALS]
    return {
        7: tbe + sum((pair(m) for m in ['CCSDT','CC3','CCSD','CC2','MP2']),[]) + [('ISR-MP2',None,None)] + [('DFT/'+f,None,None) for f in FUNCTIONALS],
        9: pair('CCSDTQ'),
        10: fref + sum((gauges(m) for m in ['LR-CC2','LR-CCSD','LR-CC3']),[]) + [('LR-CCSDT','length',None)],
        11: fref + [('EOM-CC2','length',None)] + gauges('EOM-CCSD') + [('EOM-CC3','length',None)] + gauges('LR-ADC(2)') + [('ISR-ADC(2)','length',None),('ISR-ADC(3/2)','length',None)],
        12: fref + sum((gauges('TDDFT/'+f) for f in FUNCTIONALS),[]),
        14: tbe + pair('LR-CCSDT') + pair('LR-CCSD') + [('EOM-CCSD',None,None)] + pair('LR-CC2') + [('EOM-CC2',None,None)] + pair('LR-ADC(2)') + [('ISR-ADC(2)',None,None),('ISR-ADC(3/2)',None,None)],
        15: tbe + dft,
    }


def geometries(document,digest):
    text='\n'.join(page.get_text() for page in document[33:37])
    sections=re.split(r'S7\.(\d+)\n',text)
    geometries=[]
    for number,body in zip(sections[1::2],sections[2::2]):
        lines=[line.strip() for line in body.splitlines() if line.strip() and not re.fullmatch(r'S\d+',line)]
        title=lines.pop(0)
        molecule=normalize(title.split(' (')[0])
        if molecule=='Carbon monoxide':molecule='CO'
        if molecule not in NAMES:raise ValueError(f'Unexpected geometry name {title}')
        atoms=[]
        while lines:
            element,*coordinates=lines[:4]
            if not re.fullmatch(r'[A-Z][a-z]?',element) or len(coordinates)!=3 or not all(NUMBER.fullmatch(c) for c in coordinates):
                raise ValueError(f'Unexpected coordinates {lines[:4]}')
            atoms.append(dict(element=element,coordinates=[float(c) for c in coordinates]));del lines[:4]
        record=dict(id=f'properties2021-{molecule.lower().replace(" ","-")}-GS',molecule=molecule,label='GS',
                    source_title=title,source_section='S7.'+number,coordinate_unit='bohr',
                    optimization_level='CC3(full)/aug-cc-pVTZ',atoms=atoms)
        if molecule=='Ethylene':record['source_note']='Source heading prints C2H2; the coordinate block contains C2H4 and matches canonical ethylene.'
        geometries.append(record)
    if len(geometries)!=18:raise ValueError('Expected 18 original geometries')
    annotate_geometries(ROOT,geometries)
    if any('canonical_geometry_id' not in g for g in geometries):
        raise ValueError('A source geometry has no unique canonical match')
    return dict(schema_version=2,source_sha256=digest,source_doi='10.1021/acs.jctc.0c01228.s001',geometries=geometries)


def named_rows(rows,scope):
    molecule=None;occurrences=Counter();result=[]
    for label,values in rows:
        text=normalize(label)
        for name in sorted(NAMES,key=len,reverse=True):
            if text==name or text.startswith(name+' '):
                molecule=name;text=text[len(name):].strip();break
        if molecule is None:raise ValueError('Missing molecule label')
        symmetry=re.sub(r'\s+','',text)
        if scope=='ground':
            if symmetry:raise ValueError(f'Unexpected ground-state column {symmetry}')
            symmetry='GS'
        elif not re.fullmatch(r'[AB][123]?[gu]?|A[′″]|[ΠΣΔ][+\-]?[gu]?',symmetry):
            raise ValueError(f'Unknown source symmetry {symmetry}')
        occurrences[molecule,symmetry]+=1
        result.append((molecule,symmetry,occurrences[molecule,symmetry],values))
    return result


def import_pdf(path):
    document=pymupdf.open(path)
    if len(document)!=39 or 'Sarkar' not in document[0].get_text():raise ValueError('Expected 39-page benchmark SI')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    geos=geometries(document,digest);geometry_by_name={g['molecule']:g for g in geos['geometries']}
    datasets={'ground-dipoles':{},'excited-dipoles':{},'strengths':{}}
    page_map={7:15,9:17,10:19,11:20,12:21,14:25,15:26}
    layouts=columns()
    primary_order={}
    for table,page_number in page_map.items():
        scope='ground' if table in {7,9} else 'strength' if table in {10,11,12} else 'excited'
        name={'ground':'ground-dipoles','strength':'strengths','excited':'excited-dipoles'}[scope]
        rows=named_rows(spatial_rows(document[page_number-1]),'ground' if scope=='ground' else 'excited')
        expected={7:16,9:6,10:34,11:34,12:34,14:40,15:40}[table]
        if len(rows)!=expected:raise ValueError(f'S{table}: expected {expected} rows, got {len(rows)}')
        order=[]
        for row_number,(molecule,symmetry,occurrence,values) in enumerate(rows,1):
            if len(values)!=len(layouts[table]):raise ValueError(f'S{table}: column count changed')
            key=(molecule,symmetry,occurrence)
            if table!=9:order.append((key,values[0]))
            geo=geometry_by_name[molecule]
            dataset=datasets[name]
            label='Ground state' if scope=='ground' else symmetry + (f' (source occurrence {occurrence})' if occurrence>1 else '')
            identifier='properties2021-'+hashlib.sha256(repr((scope,key)).encode()).hexdigest()[:16]
            record=dataset.setdefault(key,dict(id=identifier,molecule=molecule,molecule_id=geo['molecule_id'],
                source_state_label=symmetry,source_symmetry_occurrence=occurrence,scope=scope,stateLabel=label,
                geometry_id=geo['id'],canonical_geometry_id=geo['canonical_geometry_id'],geometry_label='GS geometry',results=[]))
            representation='magnitude' if molecule in {'HCF','Nitroxyl'} else 'signed_component'
            for col,((method,gauge,relaxation),printed) in enumerate(zip(layouts[table],values),1):
                if method=='TBE' and table in {11,12,15}:continue
                observable='oscillator_strength' if scope=='strength' else 'dipole_moment'
                value=None if printed is None else float(printed.replace('−','-'))
                source=dict(table='S'+str(table),pdf_page=page_number,table_row=row_number,value_column=col)
                measurement=dict(method=method,basis='aug-cc-pVTZ',observable=observable,unit='1' if scope=='strength' else 'D',
                                 value=value,printed_value=printed,source=source)
                if gauge:measurement['gauge']=gauge
                if relaxation:measurement['settings']=dict(orbital_response=relaxation)
                if scope!='strength':measurement['representation']=representation
                record['results'].append(measurement)
                if scope!='strength' and value is not None:
                    record['results'].append(dict(measurement,observable='dipole_moment_magnitude',value=abs(value),
                        printed_value=f'{abs(value):.3f}',original_source_value=value,
                        derivation='Absolute value of the signed source component' if representation=='signed_component' else 'Source total dipole magnitude'))
        if table in {7,10,14}:primary_order[name]=order
        if table in {11,12,15} and order!=primary_order[name]:
            raise ValueError(f'S{table}: state order or TBE differs from its primary companion table')
    source=dict(publication_doi='10.1021/acs.jctc.0c01228',supplement_doi='10.1021/acs.jctc.0c01228.s001',
        download_url='https://ndownloader.figshare.com/files/26186563',sha256=digest,
        basis_convention='All primary benchmark values and TBEs use aug-cc-pVTZ (main article Sections 3.1–3.3). TBEs include incremental CCSDTQ corrections.',
        settings=dict(frozen_core=True),dipole_convention='Signed single components in the original SI coordinate frame; HCF and nitroxyl use total magnitudes. Derived magnitudes are stored separately.',
        reference_method='TBE',reference_basis='aug-cc-pVTZ',
        reference_gauge_policy='length_reference_for_all_gauges',
        state_convention='Source-local symmetry and occurrence, not an assignment to an unverified canonical QUEST energy state.',
        statistics_note='The website computes MSE/MAE/RMSE consistently from the selected representation. For the independently checked methods, source Table S17 MSE follows norm differences whereas its MAE follows signed-component differences; see the audit.')
    for name,records in datasets.items():
        data=dict(schema_version=2,collection='PROPERTIES_2021',scope=name,source=source,
                  default_observable='oscillator_strength' if name=='strengths' else 'dipole_moment_magnitude',
                  preferred_calculation=['LR-CC3','aug-cc-pVTZ'] if name=='strengths' else ['LR-CCSD','aug-cc-pVTZ','relaxed'] if name=='excited-dipoles' else ['CCSD','aug-cc-pVTZ','relaxed'],
                  records=list(records.values()))
        (ROOT/f'data/properties/properties-2021-{name}.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        print(name,len(records),'records,',sum(len(r['results']) for r in records.values()),'measurements')
    (ROOT/'data/properties/properties-2021-geometries.json').write_text(json.dumps(geos,ensure_ascii=False,indent=2)+'\n')
    return datasets


if __name__=='__main__':import_pdf(Path(sys.argv[1]))
