const fs=require('fs'),vm=require('vm'),assert=require('assert');
class Element {
 constructor(tag,text){this.tag=tag;this.textContent=text;this.children=[];this.value='';}
 replaceChildren(...children){this.children=children;if(this.tag==='select')this.value=children[0]?.value??'';}
 append(...children){this.children.push(...children);}
 addEventListener(){}
}
const ids={};
for(const name of ['dataset','observable','molecule','level','gauge'])ids['property-'+name]=new Element('select');
for(const name of ['status','rows','benchmark','description','downloads','value-heading','gauge-label'])ids['property-'+name]=new Element('div');
ids['property-dataset'].value='esa-ground-geometry';ids['property-gauge'].value='length';
const context=vm.createContext({console,byId:id=>ids[id],element:(tag,text)=>new Element(tag,text),
 option:(label,value)=>Object.assign(new Element('option',label),{value}),manifest:{structured:{workbooks:true}},
 snapshotUrl:path=>path,json:async path=>JSON.parse(fs.readFileSync('data/properties/'+path.split('/').pop(),'utf8'))});
vm.runInContext(fs.readFileSync('website/properties.js','utf8'),context);
(async()=>{
 await vm.runInContext('openProperties()',context);
 assert.equal(ids['property-rows'].children.length,53);assert.match(ids['property-benchmark'].textContent,/MAE 0.000/);
 ids['property-observable'].value='transition_dipole_moment';vm.runInContext('updatePropertyLevels()',context);
 assert.equal(ids['property-rows'].children.length,11);
 ids['property-dataset'].value='fci-2023';await vm.runInContext('openProperties()',context);
 assert.equal(ids['property-rows'].children.length,26);
 assert.match(ids['property-rows'].children[0].children[2].children[0].href,/fci2023-BH-geometry.xyz$/);
 assert(ids['property-downloads'].children.some(link=>link.href.endsWith('QUESTDB-FCI-geometries.zip')));assert.match(ids['property-benchmark'].textContent,/MAE 0.045/);
 ids['property-level'].value=JSON.stringify(['exFCI','aug-cc-pVTZ']);vm.runInContext('updatePropertyGauge()',context);
 assert.match(ids['property-benchmark'].textContent,/MAE 0.000/);
 ids['property-observable'].value='oscillator_strength';vm.runInContext('updatePropertyLevels()',context);
 assert.equal(ids['property-gauge'].value,'length');assert.equal(ids['property-gauge'].children.length,1);
 ids['property-dataset'].value='esa-relaxed-geometry';await vm.runInContext('openProperties()',context);
 assert.equal(ids['property-rows'].children.length,14);
 ids['property-dataset'].value='esa-ground-absorption';await vm.runInContext('openProperties()',context);
 ids['property-observable'].value='energy';vm.runInContext('updatePropertyLevels()',context);
 assert.equal(ids['property-rows'].children.length,71);
 ids['property-dataset'].value='properties-2021-excited-dipoles';await vm.runInContext('openProperties()',context);
 assert.equal(ids['property-rows'].children.length,40);
 assert.match(ids['property-benchmark'].textContent,/MSE -0.010, MAE 0.134/);
 assert(ids['property-level'].children.some(option=>option.value===JSON.stringify(['LR-CCSD','aug-cc-pVTZ','unrelaxed'])));
 ids['property-observable'].value='dipole_moment';vm.runInContext('updatePropertyLevels()',context);
 assert.match(ids['property-benchmark'].textContent,/MSE 0.059, MAE 0.137/);
 ids['property-dataset'].value='properties-2021-strengths';await vm.runInContext('openProperties()',context);
 assert.equal(ids['property-rows'].children.length,34);
 assert.match(ids['property-benchmark'].textContent,/MAE 0.004/);
 ids['property-gauge'].value='velocity';vm.runInContext('renderProperties()',context);
 assert.match(ids['property-benchmark'].textContent,/length-gauge TBE.*N = 34/);
 ids['property-dataset'].value='properties-2021-ground-dipoles';await vm.runInContext('openProperties()',context);
 assert.equal(ids['property-rows'].children.length,16);
 console.log('Verified property filtering, source geometry scopes, available gauges and published dipole MAE.');
})().catch(error=>{console.error(error);process.exit(1)});
