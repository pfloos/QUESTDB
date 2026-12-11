import hashlib,json,re,sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
from xml.etree import ElementTree as ET
from openpyxl import load_workbook
from openpyxl.formula.tokenizer import Tokenizer
from openpyxl.utils.cell import range_boundaries
root=Path.cwd()
sys.path.insert(0,str(root/'website'))
from molecular_v3 import to_v2,to_v3,readable_json
from notation import transition_character
from validation import validate_molecule
from molecular_data import excitation_fields,state_transitions
sid='d240514fd96a87d1a1f5'
path=root/'data/json/MAIN/formamide.json'
doc=to_v2(json.loads(path.read_text()))
state,transition=next((s,t) for s,t in state_transitions(doc) if t['id']==sid)
old=dict(character='mixed',transition_type='ppi/nsp',orbital_character=transition_character('ppi/nsp'))
assert state['transition_type'] in ('ppi/nsp','ppi')
state.update(character='valence',transition_type='ppi')
state['source']['metadata'].update({'Type':'ppi','V/R':'V'})
transition['orbital_character']=transition_character('ppi')
validate_molecule(doc)
geo=json.loads((root/'geometries/registry.json').read_text())['geometries']
path.write_text(readable_json(to_v3(doc,geo))+'\n')
# Targeted edit to two *text* cells of the master summary only; original
# subset workbook and its printed Indacene header remain unchanged.
book=root/'data/xlsx/QUEST-All.xlsx'
original_hash=hashlib.sha256(book.read_bytes()).hexdigest()
w=load_workbook(book)
assert w['MAIN']['L426'].value==7.624 and w['MAIN']['E426'].value=="^1A'"
assert w['MAIN']['G426'].value=='M' and w['MAIN']['H426'].value=='ppi/nsp'
# Recalculate all direct COUNTIF/COUNTIFS dependents and their SUM
# totals against the actual cached cell values, preserving every formula.
cache=load_workbook(book,data_only=True)
def depends(sh,cell,coords):
 for token in Tokenizer(cell.value).items:
  if token.type!='OPERAND' or token.subtype!='RANGE':continue
  sheet,coord=token.value.rsplit('!',1) if '!' in token.value else (sh.title,token.value)
  if sheet.strip("'")!='MAIN':continue
  lo,lr,hi,hr=range_boundaries(coord)
  if any((lo or 1)<=w['MAIN'][p].column<=(hi or 16384) and (lr or 1)<=w['MAIN'][p].row<=(hr or 1048576) for p in coords):
   return True
 return False
all_formulas=[(sh,c) for sh in w for row in sh for c in row if c.data_type=='f']
direct=[(sh,c) for sh,c in all_formulas if depends(sh,c,['G426','H426'])]
def count_formula(formula,override):
 result=0
 for func,args in re.findall(r'(COUNTIFS?)\(([^)]*)\)',formula):
  fields=args.split(',')
  assert len(fields)%2==0
  tests=[]
  for coord,crit in zip(fields[::2],fields[1::2]):
   lo,lr,hi,hr=range_boundaries(coord);assert lo==hi
   criterion=crit.strip('"').lstrip('=') 
   tests.append([str(override.get(cache['MAIN'].cell(r,lo).coordinate,cache['MAIN'].cell(r,lo).value)).casefold()==criterion.casefold() for r in range(lr,hr+1)])
  result+=sum(all(x) for x in zip(*tests,strict=True))
 return result
overrides={'G426':'V','H426':'ppi'}
formula_changes={}
for sh,cell in direct:
 assert sh.title=='MAIN' and re.fullmatch(r'=COUNTIFS?\([^)]*\)(?:\+COUNTIFS?\([^)]*\))*',cell.value)
 prev=count_formula(cell.value,{})
 now=count_formula(cell.value,overrides)
 assert cache['MAIN'][cell.coordinate].value==prev,(cell.coordinate,prev)
 if prev!=now:formula_changes[cell.coordinate]=(prev,now)
assert set(formula_changes)=={'H932','F933','C945','E945'}
pending=set(formula_changes)
while pending:
 affected=[(sh,c) for sh,c in all_formulas if c.coordinate not in formula_changes and depends(sh,c,pending)]
 pending=set()
 for sh,c in affected:
  assert sh.title=='MAIN'
  m=re.fullmatch(r'=SUM\(([^)]*)\)',c.value);assert m,c.value
  lo,lr,hi,hr=range_boundaries(m[1]); cells=[cache['MAIN'].cell(r,col) for r in range(lr,hr+1) for col in range(lo,hi+1)]
  prev=sum(x.value for x in cells if isinstance(x.value,(int,float)))
  new=sum(formula_changes.get(x.coordinate,(None,x.value))[1] for x in cells if isinstance(x.value,(int,float)))
  assert prev==cache['MAIN'][c.coordinate].value
  if new!=prev:formula_changes[c.coordinate]=(prev,new);pending.add(c.coordinate)
assert set(formula_changes)=={'H932','F933','C945','E945','C948','E948'}
print("Recalculated affected formula caches:",formula_changes)
ns='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
member='xl/worksheets/sheet1.xml'
changes={'G426':('M','V'),'H426':('ppi/nsp','ppi')}
temp=book.with_suffix('.tmp.xlsx')
with ZipFile(book) as a, ZipFile(temp,'w') as b:
 ss=[ ''.join(x.text or '' for x in s.iter(ns+'t')) for s in ET.fromstring(a.read('xl/sharedStrings.xml')) ]
 for entry in a.infolist():
  raw=a.read(entry.filename)
  if entry.filename==member:
   for cell,(old_text,new_text) in changes.items():
    pat=rb'(<c r="'+cell.encode()+rb'"[^>]*><v>)([0-9]+)(</v></c>)'
    def repl(m):
     assert ss[int(m[2])]==old_text and new_text in ss
     return m[1]+str(ss.index(new_text)).encode()+m[3]
    raw,n=re.subn(pat,repl,raw); assert n==1
   for cell,(previous,current) in formula_changes.items():
    pat=rb'(<c r="'+cell.encode()+rb'"[^>]*>(?:(?!</c>).)*?<v>)([^<]+)(</v></c>)'
    def recalc(m):
     assert float(m[2])==previous
     return m[1]+str(current).encode()+m[3]
    raw,n=re.subn(pat,recalc,raw); assert n==1
  b.writestr(entry,raw)
with ZipFile(book) as a,ZipFile(temp) as b:
 assert a.namelist()==b.namelist() and b.testzip() is None
 assert {n for n in a.namelist() if a.read(n)!=b.read(n)}=={member}
 original=a.read(member);reconstructed=b.read(member)
 for cell in changes:
  pat=rb'(<c r="'+cell.encode()+rb'"[^>]*><v>)([0-9]+)(</v></c>)'
  before=re.search(pat,original)[2]
  reconstructed=re.sub(pat,lambda m:m[1]+before+m[3],reconstructed)
 for cell in formula_changes:
  pat=rb'(<c r="'+cell.encode()+rb'"[^>]*>(?:(?!</c>).)*?<v>)([^<]+)(</v></c>)'
  before=re.search(pat,original)[2]
  reconstructed=re.sub(pat,lambda m:m[1]+before+m[3],reconstructed)
 assert reconstructed==original
new=load_workbook(temp,data_only=True)
assert all(new['MAIN'][c].value==v[1] for c,v in changes.items())
assert all(new['MAIN'][c].value==v[1] for c,v in formula_changes.items())
temp.replace(book)
ledger=dict(schema_version=1,review_date='2026-12-11',authority='Explicit confirmation from QUESTDB project owner Pierre-François Loos',
    indacene_basis=dict(path='data/xlsx/QUEST-Chrom.xlsx',sheet='Indacene',cell='D3',printed_header='CCSD/6-31+G(s)',
                        author_confirmation='It is a typo for 6-31+G(d)',normalized_basis='6-31+G*',preservation='Original subset workbook remains unchanged; source header is retained in provenance.'),
    formamide=dict(path='data/json/MAIN/formamide.json',state_id=sid,previous=old,current=dict(character='valence',transition_type='ppi',orbital_character=transition['orbital_character']),
                   author_confirmation='Yes, use π → π* only',source=dict(path='data/xlsx/QUEST-Main.xlsx',sheet='Formamide',row=9,label="A' (Val, pi-pi*)"),
                   master_workbook=dict(path='data/xlsx/QUEST-All.xlsx',sheet='MAIN',original_sha256=original_hash,corrected_sha256=hashlib.sha256(book.read_bytes()).hexdigest(),
                                        cells={cell:dict(previous=pair[0],current=pair[1]) for cell,pair in changes.items()},
                                        recalculated_formula_caches={cell:dict(previous=pair[0],current=pair[1]) for cell,pair in formula_changes.items()})))
(root/'data/audits/p5-author-confirmations-2026-12-11.json').write_text(json.dumps(ledger,ensure_ascii=False,indent=2)+'\n')
print('Verified explicit Formamide state correction and exactly two master text-cell changes and six corrected cached formula values; formulas unchanged.')
