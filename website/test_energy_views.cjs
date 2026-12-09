"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const assert = require("assert");
const directory = process.argv[2] ?? "site";
const app = fs.readFileSync("website/app.js", "utf8");
const benchmark = fs.readFileSync("website/benchmark.js", "utf8");
const context = vm.createContext({
    metadata: /^(?:Size|Group|Spin|TBE(?:\/|$)|%|f\s*\[)/i,
    neutralBasisSuffix: /\s*\/\s*(AV[DTQ56]Z|aug-cc-pV[DTQ56]Z|cc-pV[DTQ56]Z)\s*$/i,
    defaultNeutralBasis: "aug-cc-pVTZ",
    stateText: row => row.state,
    specKey: (method, basis) => JSON.stringify([method, basis]),
});
function install(source, start, end) {
    vm.runInContext(source.slice(source.indexOf(start), source.indexOf(end)), context);
}
install(app, "function stateParts(", "function normal(");
install(app, "function stateText(", "// Checkbox menus");
assert.equal(vm.runInContext('stateOptionText("1 ^2 B_1")', context), "1 ²B₁");
assert.equal(vm.runInContext('stateOptionText("1 ^2 Σ_g^+")', context), "1 ²Σ(g)⁺");
assert.equal(vm.runInContext('stateOptionText("^1 A_1")', context), "¹A₁");
install(app, "function normalizedBasis(", "function referenceLabel(");
install(app, "function computations(", "function stateText(");
install(benchmark, "function benchmarkStates(", "async function loadBenchmark(");
const manifest = JSON.parse(fs.readFileSync(path.join(directory, "data/manifest.json")));
let added = 0;
const chargedDescriptions = new Set();
const coreDescriptions = new Set();
for (const collection of manifest.collections) {
    const rows = JSON.parse(fs.readFileSync(path.join(directory, `data/${collection.id}.json`)));
    const file = path.join(directory, `data/v2/${collection.id}-calculations.json`);
    const descriptions = collection.id === "valence_IPs" ? JSON.parse(fs.readFileSync(path.join(directory,"data/v2/valence-state-metadata.json"))).states : {};
    const extra = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file)) : {};
    for (const row of rows) {
        if (row.collection === "valence_IPs") {
            row.stateDescription = descriptions[row.stateId];
            assert(row.electronicStateLabel && row.stateDescription.configuration);
            assert.equal(row.spin, 2);
            chargedDescriptions.add(row.stateId);
        }
        if (row.collection === "core_IPs") {
            assert.equal(row.coreTarget.atomic_shell,"1s");
            assert(row.coreTarget.element && Number.isInteger(row.coreTarget.hf_orbital_index));
            coreDescriptions.add(row.stateId);
        }
        row.additionalCalculations = extra[row.stateId]?.calculations ?? [];
        row.additionalReferences = extra[row.stateId]?.references ?? [];
        added += row.additionalCalculations.length;
    }
    context.rows = rows;
    const states = vm.runInContext("benchmarkStates(rows)", context);
    assert.equal(states.length, new Set(rows.map(r => r.stateId)).size);
    for (const state of states) for (const result of state.calculations.values()) {
        assert(Number.isFinite(result.energy));
        assert(result.method && result.basis);
    }
}
assert.equal(chargedDescriptions.size,100);
assert.equal(coreDescriptions.size,84);
assert(added > 10000, "Expected the detailed workbook results to reach the benchmark entry point");
console.log(`Validated energy benchmark views with ${added} additional workbook calculations.`);
