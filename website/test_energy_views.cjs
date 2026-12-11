"use strict";

const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const directory = process.argv[2] ?? "site";
const app = fs.readFileSync("website/app.js", "utf8");
const benchmark = fs.readFileSync("website/benchmark.js", "utf8");
const read = file => JSON.parse(fs.readFileSync(path.join(directory, file)));
const manifest = read("data/manifest.json");
const requests = [];
function element(tag, textContent) {
    return {tag, textContent, children: [],
        append(...nodes) { this.children.push(...nodes); },
        replaceChildren(...nodes) { this.children = nodes; }};
}
const context = vm.createContext({
    manifest,
    element,
    sorted: values => [...new Set(values)].sort(),
    cache: new Map(),
    defaultNeutralBasis: "aug-cc-pVTZ",
    snapshotUrl: file => file,
    json: async file => {
        requests.push(file);
        return read(file);
    },
    specKey: (method, basis) => JSON.stringify([method, basis]),
});

function install(source, start, end) {
    vm.runInContext(source.slice(source.indexOf(start), source.indexOf(end)), context);
}

install(app, "function displayMethod(", "function option(");
install(app, "function sourceLink(", "function stateParts(");
install(app, "function stateParts(", "function normal(");
install(app, "function fixed(", "function systemText(");
install(app, "function calculationSources(", "let detailGeneration");
install(app, "function loadCollection(", "// Checkbox menus");
install(benchmark, "function benchmarkStates(", "async function loadBenchmark(");

function calculations(row) {
    context.row = row;
    return JSON.parse(vm.runInContext("JSON.stringify(computations(row))", context));
}

function legacyCalculations(row) {
    if (!row.fields) return [[row.method, row.basis, row.energy]];
    const metadata = /^(?:Size|Group|Spin|TBE(?:\/|$)|%|f\s*\[)/i;
    const basisSuffix = /\s*\/\s*(AV[DTQ56]Z|aug-cc-pV[DTQ56]Z|cc-pV[DTQ56]Z)\s*$/i;
    return Object.entries(row.fields)
        .filter(([key, value]) => Number.isFinite(value) && !metadata.test(key))
        .map(([label, energy]) => {
            const suffix = label.match(basisSuffix);
            const basis = row.methodBases?.[label] ?? suffix?.[1] ?? "aug-cc-pVTZ";
            context.basis = basis;
            return [suffix ? label.slice(0, suffix.index) : label,
                vm.runInContext("normalizedBasis(basis)", context), energy];
        });
}

async function main() {
    assert.equal(vm.runInContext('stateOptionText("1 ^2 B_1")', context), "1 ²B₁");
    assert.equal(vm.runInContext('stateOptionText("1 ^2 Σ_g^+")', context), "1 ²Σ(g)⁺");
    assert.equal(vm.runInContext('stateOptionText("^1 A_1")', context), "¹A₁");
    assert.equal(vm.runInContext('displayMethod("Delta ROHF")', context), "Δ ROHF");
    assert.equal(vm.runInContext('displayMethod("BSE/G0W0@HF")', context), "BSE/G₀W₀@HF");
    assert.equal(vm.runInContext('energyText({collection: "core_IPs"}, 539.865)', context), "539.87");
    assert.equal(vm.runInContext('energyText({collection: "valence_IPs"}, 15.2375)', context), "15.238");
    assert.equal(vm.runInContext('energyText({collection: "MAIN"}, 7.5)', context), "7.500");
    assert.equal(vm.runInContext('energyText({collection: "MAIN"}, null)', context), "—");

    const coreRow = read("data/core_IPs.json")[0];
    context.coreRow = coreRow;
    const table = vm.runInContext("energyMatrix(coreRow, [coreRow])", context).children[0];
    const link = table.children[1].children[0].children[1].children[0];
    assert.match(link.textContent, /^\d+\.\d{2}$/);
    assert.equal(link.href, `${manifest.repository}/blob/${manifest.revision}/${coreRow.source}`);

    let added = 0, linkedMR = 0;
    const chargedDescriptions = new Set();
    const coreDescriptions = new Set();
    for (const collection of manifest.collections) {
        const {id} = collection;
        const legacy = read(`data/${id}.json`);
        const parent = collection.kind === "neutral" ? "data/json" : "charged";
        context.id = id;
        requests.length = 0;
        const rows = await vm.runInContext("loadCollection(id)", context);
        assert.deepEqual(requests, [`data/v2/collections/${id}.json`]);
        assert.equal(rows.length, legacy.length);

        for (const [index, row] of rows.entries()) {
            const original = legacy[index];
            assert.equal(row.source, `${parent}/${id}/${row.moleculeId}.json`);
            context.source = row.source;
            assert.equal(vm.runInContext("sourceLink(source)", context),
                `${manifest.repository}/blob/${manifest.revision}/${row.source.split("/").map(encodeURIComponent).join("/")}`);
            for (const key of ["stateId", "moleculeId", "source", "geometryId", "benchmarkXyz", "method",
                "basis", "energy", "referenceQZ", "uncertainty", "weight", "safe", "strength", "fluorescence"]) {
                assert.equal(row[key] ?? null, original[key] ?? null, `${id} ${row.stateId}: ${key}`);
            }
            const signature = result => [result.method, result.basis, result.energy];
            assert.deepEqual(calculations(row).map(signature), legacyCalculations(original));
            if (id === "valence_IPs") {
                assert(row.electronicStateLabel && row.stateDescription.configuration);
                assert.equal(row.spin, 2);
                chargedDescriptions.add(row.stateId);
            }
            if (id === "core_IPs") {
                assert.equal(row.coreTarget.atomic_shell, "1s");
                assert(row.coreTarget.element && Number.isInteger(row.coreTarget.hf_orbital_index));
                coreDescriptions.add(row.stateId);
            }
        }

        const detailed = await vm.runInContext("loadDetailedCollection(id)", context);
        const expectedRequests = [`data/v2/collections/${id}.json`];
        if (manifest.structured.calculation_files.includes(id)) {
            expectedRequests.push(`data/v2/${id}-calculations.json`);
        }
        assert.deepEqual(requests, expectedRequests);
        if (id === "TM") {
            const avdz = detailed.filter(row => calculations(row).some(result =>
                result.basis === "aug-cc-pVDZ" && Number.isFinite(result.energy)));
            assert.equal(new Set(avdz.map(row => row.moleculeId)).size, 11);
            assert(avdz.length >= 60, "Explorer must expose AVDZ workbook data for transition metals");
        }
        linkedMR += detailed.reduce((total, row) => total + (row.multireference?.length ?? 0), 0);
        if (id === "MAIN") {
            const sourceRow = detailed.find(r => r.multireference?.some(e => e.relationship === "rounded_historical_value"));
            assert(sourceRow, "Higher-precision MR sources must be accessible separately");
            assert.deepEqual(calculations(sourceRow), calculations({...sourceRow, multireference: []}));
            context.sourceRow = sourceRow;
            const rendered = vm.runInContext("multireferenceTable(sourceRow, sourceRow.multireference)", context);
            assert.equal(rendered.children[0].children[1].children.length, sourceRow.multireference.length);
        }
        added += detailed.reduce((total, row) => total + (row.additionalCalculations?.length ?? 0), 0);
        context.rows = detailed;
        const states = vm.runInContext("benchmarkStates(rows)", context);
        assert.equal(states.length, new Set(rows.map(row => row.stateId)).size);
        for (const state of states) {
            for (const result of state.calculations.values()) {
                assert(Number.isFinite(result.energy));
                assert(result.method && result.basis);
            }
        }
    }

    const mainProperties = Object.values(read("data/v2/MAIN-properties.json")).flat();
    context.historicalProperty = mainProperties.find(item => item.source.path.startsWith("data/json/"));
    assert.equal(context.historicalProperty.sourceRevision, manifest.historicalSources);
    assert(vm.runInContext('sourceLink(historicalProperty.source.path, "blob", historicalProperty.sourceRevision)', context)
        .startsWith(`${manifest.repository}/blob/${manifest.historicalSources}/data/json/`));
    assert(mainProperties.some(item => item.source.path.startsWith("data/xlsx/") && !item.sourceRevision));

    assert.equal(chargedDescriptions.size, 100);
    assert.equal(coreDescriptions.size, 84);
    assert.equal(added, manifest.structured.calculation_counts.calculations);
    assert.equal(linkedMR, manifest.structured.calculation_counts.multireference);
    assert(linkedMR > 4000, "Reviewed MR source variants must be accessible in state details");
    assert(added > 10000, "Expected detailed workbook results at the benchmark entry point");
    console.log(`Validated collection-index loading, legacy-value parity and ${added} lazily loaded benchmark calculations.`);
}

main().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
