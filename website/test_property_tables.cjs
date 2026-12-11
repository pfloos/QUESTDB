const fs=require('fs'),vm=require('vm'),assert=require('assert/strict');
class Element {
 constructor(tag,text){this.tag=tag;this.textContent=text;this.children=[];this.value='';}
 replaceChildren(...children){this.children=children;if(this.tag==='select')this.value=children[0]?.value??'';}
 append(...children){this.children.push(...children);}
 addEventListener(){}
}
const ids={};
for(const name of ['dataset','observable','molecule','level','gauge'])ids['property-'+name]=new Element('select');
for(const name of ['status','rows','benchmark','description','downloads','value-heading','gauge-label'])ids['property-'+name]=new Element('div');
const directory=process.argv[2]??'site';
const context=vm.createContext({console,byId:id=>ids[id],element:(tag,text)=>new Element(tag,text),
 option:(label,value)=>Object.assign(new Element('option',label),{value}),manifest:{structured:{workbooks:true}},
 snapshotUrl:path=>path,json:async path=>JSON.parse(fs.readFileSync(directory+'/'+path,'utf8'))});
const app=fs.readFileSync('website/app.js','utf8');
vm.runInContext(app.slice(app.indexOf("function stateParts("), app.indexOf("function normal(")),context);
vm.runInContext(app.slice(app.indexOf("function displayMethod("), app.indexOf("function option(")),context);
vm.runInContext(fs.readFileSync('website/properties.js','utf8'),context);
(async()=>{
 ids['property-dataset'].value='naim-2024-two-photon';
 await vm.runInContext('openProperties()',context);
 assert.equal(ids['property-observable'].value,'two_photon_transition_strength');
 assert.equal(ids['property-level'].value,JSON.stringify(['Q-CC3','aug-cc-pVDZ']));
 assert(ids['property-rows'].children.length>100);
 assert.match(ids['property-benchmark'].textContent,/Reference Q-CC3\/aug-cc-pVDZ.*N = \d+/);
 const rows=ids['property-rows'].children;
 assert(rows.some(r=>r.children[6].children.some(c=>typeof c==='string'&&c.includes('Excluded from statistics'))));
 const first=rows[0]; assert.match(first.children[2].children[0].href,/naim-tpa-.*\.xyz$/);
 assert(fs.existsSync(directory+'/'+first.children[2].children[0].href));
 ids['property-level'].value=JSON.stringify(['CAM-B3LYP','aug-cc-pVDZ']);
 vm.runInContext('updatePropertyGauge()',context);
 assert.equal(ids['property-gauge'].value,'velocity');
 assert.match(ids['property-benchmark'].textContent,/length-gauge Q-CC3/);
 ids['property-dataset'].value='chrayteh-2021-main';
 await vm.runInContext('openProperties()',context);
 assert.equal(ids['property-observable'].value,'oscillator_strength');
 assert(ids['property-rows'].children.length>=20);
 ids['property-level'].value=JSON.stringify(['TBE','CBS']);
 vm.runInContext('updatePropertyGauge()',context);
 assert(ids['property-rows'].children.some(r=>String(r.children[3].textContent).includes('±')));
 ids['property-observable'].value='dipole_moment';
 vm.runInContext('updatePropertyLevels()',context);
 ids['property-level'].value=JSON.stringify(['TBE','CBS','relaxed']);
 vm.runInContext('updatePropertyGauge()',context);
 assert(ids['property-rows'].children.some(r=>r.children[6].children.some(c=>typeof c==='string'&&c.includes('table prose disagreement'))));
 assert(fs.existsSync(directory+'/downloads/QUESTDB-TPA-geometries.zip'));
 assert(fs.existsSync(directory+'/downloads/QUESTDB-Chrayteh-2021-geometries.zip'));
 for (const dataset of ['chrayteh-2021-supplement','properties-2021-reference-construction','properties-2021-software-comparisons']) {
     ids['property-dataset'].value=dataset; await vm.runInContext('openProperties()',context);
     assert(ids['property-rows'].children.length>0);
     assert.match(ids['property-benchmark'].textContent,/no automatic reference/);
 }
 console.log('Validated interactive two-photon and basis-set datasets, flags, reference policies and XYZ downloads.');
})().catch(error=>{console.error(error);process.exit(1)});
