import json, re, math, sys, hashlib
from pathlib import Path
from zipfile import ZipFile
from openpyxl import load_workbook
from openpyxl.formula.tokenizer import Tokenizer
from openpyxl.utils.cell import range_boundaries
p=Path(sys.argv[1]); audit=Path(sys.argv[2]); dest=Path(sys.argv[3]); ledger=Path(sys.argv[4])
old_hash=hashlib.sha256(p.read_bytes()).hexdigest()
fixes=[x for x in json.loads(audit.read_text())['workbooks']['master_comparison']['review_cells'] if x['status']=='differing_curated_value']
assert len(fixes)==31
by_sheet={s:{x['cell']:x for x in fixes if x['sheet']==s} for s in ('MAIN','RAD')}
w=load_workbook(p)
# Prove none of the expanded formula references depend on these cells.
for sh in w:
 for row in sh:
  for c in row:
   if c.data_type!='f': continue
   assert isinstance(c.value,str)
   for token in Tokenizer(c.value).items:
    if token.type!='OPERAND' or token.subtype!='RANGE':continue
    sheet,coord=(token.value.rsplit('!',1) if '!' in token.value else (sh.title,token.value))
    if sheet.strip("'") not in by_sheet: continue
    lo,lr,hi,hr=range_boundaries(coord)
    assert all(not(lo<=w[sheet.strip("'")][a].column<=hi and lr<=w[sheet.strip("'")][a].row<=hr) for a in by_sheet[sheet.strip("'")]), (sh.title,c.coordinate,c.value)
sheet_names={'xl/worksheets/sheet1.xml':'MAIN','xl/worksheets/sheet2.xml':'RAD'}
with ZipFile(p) as src, ZipFile(dest,'w') as out:
 for entry in src.infolist():
  raw=src.read(entry.filename)
  if entry.filename in sheet_names:
   for coord,x in by_sheet[sheet_names[entry.filename]].items():
    pattern=rb'(<c r="'+coord.encode()+rb'"[^>]*><v>)([^<]+)(</v></c>)'
    def replace(m):
     assert math.isclose(float(m[2]),x['source_value'],abs_tol=1e-10)
     return m[1]+str(x['curated_value']).encode()+m[3]
    raw,n=re.subn(pattern,replace,raw); assert n==1,(coord,n)
  out.writestr(entry,raw)
# Every changed XML byte is inside exactly those numeric value tags.
with ZipFile(p) as a, ZipFile(dest) as b:
 assert a.namelist()==b.namelist() and b.testzip() is None
 assert {n for n in a.namelist() if a.read(n)!=b.read(n)}==set(sheet_names)
 for n,s in sheet_names.items():
  delta=b.read(n)
  for coord,x in by_sheet[s].items():
   pat=rb'(<c r="'+coord.encode()+rb'"[^>]*><v>)([^<]+)(</v></c>)'
   old=re.search(pat,a.read(n))[2]
   delta=re.sub(pat,lambda m:m[1]+old+m[3],delta)
  assert delta==a.read(n)
nw=load_workbook(dest,data_only=True)
for s,items in by_sheet.items():
 for c,x in items.items(): assert nw[s][c].value==x['curated_value']
ledger.write_text(json.dumps({'path':'data/xlsx/QUEST-All.xlsx','original_sha256':old_hash,'corrected_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'scope':'Synchronization of the master summary with previously reviewed molecular JSON values; original subset workbooks and DOCX sources unchanged. No formula references the modified cells.','corrections':fixes},indent=2,ensure_ascii=False)+'\n')
print('Verified 31 changes, no dependent formulas, all other workbook bytes unchanged within each member.')
