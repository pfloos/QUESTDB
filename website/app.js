"use strict";

const byId = id => document.getElementById(id);
const ui = Object.fromEntries(
    ["snapshot", "query", "safe", "export", "status", "error", "head", "rows", "prev",
        "page", "next", "detail", "detail-title", "detail-source", "detail-fields"]
        .map(id => [id, byId(id)])
);
const cache = new Map();
const pageSize = 40;
const defaultNeutralBasis = "aug-cc-pVTZ";
const characterNames = {V: "Valence", R: "Rydberg", M: "Mixed"};
const spinNames = {1: "Singlet", 2: "Doublet", 3: "Triplet", 4: "Quartet", 5: "Quintet"};
let manifest, moleculePromise, explorePromise, exploreReady = false;
let filtered = [], page = 0, exploreRows = [];
const alphabetical = new Intl.Collator();
const numerical = new Intl.Collator(undefined, {numeric: true});
const moleculeSearch = new Map();

function element(tag, text) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
}

function displayMethod(method) {
    return typeof method === "string" ? method
        .replace(/\bDelta\b/g, "Δ")
        .replace(/G([01])W([01])/g, (_, g, w) => `G${"₀₁"[g]}W${"₀₁"[w]}`) : method;
}

function option(label, value) {
    const node = element("option", label);
    node.value = value;
    return node;
}

// Preserve source codes for filtering; missing labels do not imply an orbital assignment.
function transitionType(row) {
    if (!row.fields) return null;
    const code = String(row.type ?? "").trim();
    return !code || code === "n.d." ? "unspecified" : code;
}

function transitionTypeLabel(code) {
    const labels = {
        ppi: "π → π*", npi: "n → π*", spi: "σ → π*",
        nsi: "n → σ*", psi: "π → σ*", nspi: "(n/σ) → π*",
        pis: "π → σ", ns: "n → σ",
        "n3p/ppi": "n → 3p / π → π* (mixed)",
        dou: "Double excitation", unspecified: "Unspecified",
    };
    if (labels[code]) return labels[code];
    const rydberg = /^([np])([34][spd])$/.exec(code);
    if (rydberg) return `${rydberg[1] === "p" ? "π" : "n"} → ${rydberg[2]}`;
    const atomic = /^(si|[2345][spd])([345][spd])$/.exec(code);
    if (atomic) return `${atomic[1] === "si" ? "σ" : atomic[1]} → ${atomic[2]}`;
    // Keep uncommon legacy codes verbatim rather than guess their meaning.
    return `${code} (source label)`;
}

function choices(select, label, values) {
    select.replaceChildren(option(label, ""), ...values.map(value => option(value, value)));
}

function sorted(values) {
    return [...new Set(values.filter(value => value != null && value !== ""))]
        .sort(numerical.compare);
}

async function json(path) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 15000);
    try {
        const response = await fetch(path, {signal: controller.signal});
        if (!response.ok) throw new Error(`The data request returned HTTP ${response.status}.`);
        return await response.json();
    } catch (error) {
        if (controller.signal.aborted) throw new Error("The data request timed out.");
        if (error instanceof TypeError) throw new Error("The data request could not connect.");
        throw error;
    } finally {
        clearTimeout(timer);
    }
}

function loadMolecules() {
    if (!moleculePromise) {
        moleculePromise = json(snapshotUrl("data/molecules.json")).catch(error => {
            moleculePromise = null;
            throw error;
        });
    }
    return moleculePromise;
}

function showLoadError(status, message, retry) {
    const button = element("button", "Retry");
    button.type = "button";
    button.addEventListener("click", retry);
    status.replaceChildren(message + " ", button);
}

function snapshotUrl(path) {
    const encoded = path.split("/").map(encodeURIComponent).join("/");
    return `${encoded}?v=${encodeURIComponent(manifest.revision)}`;
}

function sourceLink(path, type = "blob", revision = manifest.revision) {
    return `${manifest.repository}/${type}/${revision}/${path.split("/").map(encodeURIComponent).join("/")}`;
}

function stateParts(value, leadingIndex = "multiplicity") {
    const text = String(value ?? "").trim().replace(/["“”]/g, "″").replace(/’/g, "′");
    const match = /^(?:(\d+)\s+(?=\^))?(?:\^\s*(\d+)\s*|(\d+)\s*)?\\*(Sigma|Pi|Delta|Phi|Gamma|[ΣΠΔΦΓA-Z])(?:_(?:\{([\da-z]+)\}|([\da-z]+))|(\d*[gu]?))\^?([+\-'′″−]*)([gu]?)(\s*(?:\[F\]|\(.*\)))?$/.exec(text);
    if (!match) return null;
    const [, root, spin, leading, label, braced, bare, compact, signs, trailingParity, note] = match;
    const symbol = {Sigma: "Σ", Pi: "Π", Delta: "Δ", Phi: "Φ", Gamma: "Γ"}[label] ?? label;
    const subscript = (braced ?? bare ?? compact) + trailingParity;
    const superscript = signs.replace(/['′]{2}/g, "″").replace(/'/g, "′").replace(/-/g, "−");
    // Compact indices in the ESA source denote symmetry roots.
    const multiplicity = spin ?? (leadingIndex === "multiplicity" ? leading : "");
    return [multiplicity ?? "", symbol, subscript, superscript, note ? " " + note.trim() : "",
        root ?? (leadingIndex === "root" ? leading ?? "" : "")];
}

function stateLabel(value, leadingIndex) {
    const parts = stateParts(value, leadingIndex);
    const label = element("span", parts ? "" : value ?? "—");
    if (parts) {
        const [multiplicity, symbol, subscript, superscript, note, root] = parts;
        label.className = "state-label";
        if (root) label.append(root + " ");
        if (multiplicity) label.append(element("sup", multiplicity));
        label.append(symbol);
        if (subscript) label.append(element("sub", subscript));
        if (superscript) label.append(element("sup", superscript));
        if (note) label.append(note);
    }
    return label;
}

function stateOptionText(value) {
    const parts = stateParts(value);
    if (!parts) return value;
    const [multiplicity, symbol, subscript, superscript, note, root] = parts;
    const sub = {"0":"₀","1":"₁","2":"₂","3":"₃","4":"₄","5":"₅","6":"₆","7":"₇","8":"₈","9":"₉",a:"ₐ",e:"ₑ",i:"ᵢ",o:"ₒ",u:"ᵤ",v:"ᵥ"};
    const suffix = [...subscript].every(char => Object.hasOwn(sub, char))
        ? [...subscript].map(char => sub[char]).join("") : (subscript ? `(${subscript})` : "");
    return (root ? root + " " : "") + [...multiplicity].map(digit => "⁰¹²³⁴⁵⁶⁷⁸⁹"[digit]).join("") + symbol + suffix
        + superscript.replace(/\+/g, "⁺").replace(/−/g, "⁻") + note;
}

function geometryLabel(value) {
    const match = /^(ES|[ST])(\d+)$|^([CDS])(\d+[dhv]?)$/.exec(value ?? "");
    if (!match) return element("span", value ?? "—");
    const label = element("span", match[1] ?? match[3]);
    label.className = "state-label";
    label.append(element("sub", match[2] ?? match[4]));
    return label;
}

function normal(value) {
    return String(value ?? "").normalize("NFKC").toLowerCase()
        .replace(/[^\p{L}\p{N}]+/gu, "");
}

function moleculeSearchKey(value) {
    const text = value.trim();
    return normal(text) + (/[+-]$/.test(text) ? text.slice(-1) : "");
}

function fixed(value, digits = 3) {
    return Number.isFinite(value) ? value.toFixed(digits) : "—";
}

const energyFormat = Object.fromEntries([2, 3].map(digits =>
    [digits, new Intl.NumberFormat("en-US", {minimumFractionDigits: digits, maximumFractionDigits: digits, useGrouping: false})]));

function energyText(row, value) {
    return Number.isFinite(value) ? energyFormat[manifest.energyDecimals[row.collection]].format(value) : "—";
}

function systemText(row, formatted = false) {
    const formula = formatted ? String(row.formula).replace(/\d/g, digit => "₀₁₂₃₄₅₆₇₈₉"[digit]) : row.formula;
    return [row.name ?? row.molecule, formula === row.name ? null : formula, row.site].filter(Boolean).join(" · ");
}

function moleculeLabel(row, includeSite = true) {
    const label = element("span", row.name ?? row.molecule);
    if (row.formula && row.formula !== (row.name ?? row.molecule)) {
        label.append(" (", ...row.formula.split(/(\d+)/).map((part, i) =>
            i % 2 ? element("sub", part) : part), ")");
    }
    if (includeSite && row.site) label.append(` · ${row.site}`);
    return label;
}

function moleculeLink(row) {
    const link = element("a");
    link.href = `#molecule?id=${encodeURIComponent(row.moleculeId)}`;
    link.append(moleculeLabel(row));
    return link;
}

function collectionName(id) {
    return manifest.collections.find(collection => collection.id === id)?.name ?? id;
}

function loadCollection(id) {
    if (!cache.has(id)) {
        const directory = manifest.structured.collection_index;
        cache.set(id, json(snapshotUrl(`${directory}/${id}.json`))
            .then(({rows, descriptions, levels}) => rows.map(row => {
                if (row.curatedCalculations) {
                    row.curatedCalculations = row.curatedCalculations.map(([index, energy]) => {
                        const [method, basis, field] = levels[index];
                        return {method, basis, field, energy};
                    });
                }
                const description = descriptions[row.stateId];
                if (description) row.stateDescription = description;
                return row;
            }))
            .catch(error => {
                cache.delete(id);
                throw error;
            }));
    }
    return cache.get(id);
}

function normalizedBasis(basis) {
    return basis.replace(/^AV([DTQ56]Z)$/i, (_, tail) => "aug-cc-pV" + tail.toUpperCase())
        .replace(/^(aug-cc-p|cc-p)(C?V[DTQ56]Z)$/i, (_, prefix, tail) => prefix.toLowerCase() + tail.toUpperCase());
}

const detailedCollectionCache = new Map();
function loadDetailedCollection(group) {
    if (!manifest.structured?.calculation_files?.includes(group)) return loadCollection(group);
    if (!detailedCollectionCache.has(group)) detailedCollectionCache.set(group,
        Promise.all([loadCollection(group), json(snapshotUrl(`data/v2/${group}-calculations.json`))])
            .then(([rows, data]) => rows.map(row => ({...row,
                additionalCalculations: data[row.stateId]?.calculations ?? [],
                additionalReferences: data[row.stateId]?.references ?? [],
                multireference: data[row.stateId]?.multireference ?? []})))
            .catch(error => {detailedCollectionCache.delete(group); throw error;}));
    return detailedCollectionCache.get(group);
}

function referenceLabel(reference) {
    return reference.replace(/^TBE\/(.+)$/, (_, basis) => `TBE / ${normalizedBasis(basis)}`);
}

function computations(row) {
    if (!row.fields) return [{method: row.method, basis: normalizedBasis(row.basis), energy: row.energy,
        ...(row.settings ? {settings: row.settings} : {})}];
    const original = row.curatedCalculations;
    const present = new Set(original.map(result => JSON.stringify([result.method, result.basis])));
    return [...original, ...(row.additionalCalculations ?? []).filter(result =>
        !present.has(JSON.stringify([result.method, result.basis])))];
}

function stateText(row) {
    if (row.coreTarget) return `${row.coreTarget.orbital_label}${row.site ? ` · ${row.site}` : ""}`;
    const suffix = row.root ? ` #${row.root}` : row.occurrence > 1 ? ` (${row.occurrence})` : "";
    return stateOptionText(row.displayStateLabel ?? row.electronicStateLabel ?? row.coreTarget?.orbital_label ?? row.state.trim()) + (row.electronicStateLabel ? ` (${row.state.toLowerCase()} #${row.root})` : suffix);
}

function stateButton(row) {
    const button = element("button");
    button.className = "row-link";
    button.type = "button";
    button.append(stateLabel(row.displayStateLabel ?? row.electronicStateLabel ?? row.coreTarget?.orbital_label ?? row.state.trim()));
    button.title = row.electronicStateLabel ? `${row.state}, source array root ${row.root}` : stateText(row);
    if (row.root) button.append(` #${row.root}`);
    if (row.occurrence > 1) button.append(` (${row.occurrence})`);
    button.addEventListener("click", () => showDetails(row));
    return button;
}

// Checkbox menus keep multiple selections usable on touchscreens and keyboards.
function createFilter(target, label, change, empty = "All") {
    const details = element("details");
    details.className = "filter-menu";
    const summary = element("summary");
    const options = element("div");
    options.className = "filter-options";
    const clear = element("button", empty === "All" ? "Clear selection" : "Clear");
    clear.type = "button";
    const list = element("div");
    options.append(clear, list);
    details.append(summary, options);
    target.append(details);
    let items = new Map();
    const filter = {
        selected: () => [...items].filter(([, item]) => item.input.checked).map(([value]) => value),
        set(values) {
            const wanted = new Set(values);
            for (const [value, item] of items) item.input.checked = wanted.has(value);
            update();
        },
        options(values, format = value => value) {
            const previous = filter.selected();
            items = new Map(values.map(value => {
                value = String(value);
                const item = element("label");
                const input = element("input");
                input.type = "checkbox";
                const text = element("span", format(value));
                const count = element("small");
                item.append(input, text, count);
                return [value, {input, item, count}];
            }));
            list.replaceChildren(...[...items.values()].map(item => item.item));
            target.hidden = !items.size;
            filter.set(previous);
        },
        counts(counts) {
            for (const [value, {input, count}] of items) {
                const total = counts.get(value) ?? 0;
                input.disabled = total === 0 && !input.checked;
                count.textContent = total.toLocaleString();
            }
        },
    };
    function update() {
        const count = filter.selected().length;
        summary.textContent = `${label} · ${count || empty}`;
        clear.disabled = !count;
    }
    details.addEventListener("toggle", () => {
        if (details.open) for (const other of document.querySelectorAll(".filter-menu[open]")) {
            if (other !== details) other.open = false;
        }
    });
    details.addEventListener("keydown", event => {
        if (event.key === "Escape" && details.open) {
            details.open = false;
            summary.focus();
        }
    });
    list.addEventListener("change", () => { update(); change(); });
    clear.addEventListener("click", () => { filter.set([]); change(); summary.focus(); });
    return filter;
}

document.addEventListener("click", event => {
    for (const menu of document.querySelectorAll(".filter-menu[open]")) {
        if (!menu.contains(event.target)) menu.open = false;
    }
});

function csvField(value) {
    if (value == null) return "";
    if (typeof value === "number") return String(value);
    const text = String(value);
    const safeText = /^[\s]*[=+@-]/.test(text) ? "'" + text : text;
    return '"' + safeText.replaceAll('"', '""') + '"';
}

function downloadCsv(name, records) {
    const csv = records.map(row => row.map(csvField).join(",")).join("\r\n");
    const url = URL.createObjectURL(new Blob([csv], {type: "text/csv;charset=utf-8"}));
    const link = element("a");
    link.href = url;
    link.download = `QUESTDB-${name}-${manifest.revision.slice(0, 12)}.csv`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const facetValues = {
    collection: row => [row.collection],
    method: row => row.calculations.map(item => item.method),
    basis: row => row.calculations.map(item => item.basis),
    character: row => [row.character],
    type: row => [transitionType(row)],
    spin: row => [row.spin],
    transition: row => [row.fields ? (row.fluorescence ? "Fluorescence" : "Vertical excitation") : row.state],
};
const facetLabels = {collection: "Collection", method: "Method", basis: "Basis set", character: "Character",
    spin: "Multiplicity", type: "Transition type", transition: "Transition"};
const facetFormats = {collection: collectionName, character: value => characterNames[value] ?? value,
    spin: value => spinNames[value] ?? value, type: transitionTypeLabel, method: displayMethod};
const exploreFilters = Object.fromEntries(Object.keys(facetValues).map(key =>
    [key, createFilter(byId(key), facetLabels[key], () => { page = 0; renderExplore(); })]));
const columns = ["Molecule", "State", "Collection", "Character", "Method", "Basis", "Energy (eV)",
    `${referenceLabel("TBE/AVTZ")} (eV)`, `${referenceLabel("TBE/AVQZ")} (eV)`, "Z", "Safe"];

function matchesCalculation(calculation, selections) {
    return (!selections.method.size || selections.method.has(calculation.method))
        && (!selections.basis.size || selections.basis.has(calculation.basis));
}

function recordValues(row, selections) {
    const selected = row.calculations.filter(calculation => matchesCalculation(calculation, selections));
    const showMethods = !row.fields || selections.method.size || selections.basis.size;
    const single = selected.length === 1 ? selected[0] : null;
    return [systemText(row), stateText(row), collectionName(row.collection),
        characterNames[row.character] ?? row.character,
        showMethods ? single?.method ?? `${selected.length} selected` : "TBE",
        showMethods ? single?.basis ?? "See state details" : defaultNeutralBasis,
        showMethods ? single?.energy : row.energy, row.fields ? row.energy : null, row.referenceQZ, row.weight, row.safe];
}

function renderExplore() {
    if (!exploreReady) return;
    const query = ui.query.value.trim();
    const exact = moleculeSearch.get(moleculeSearchKey(query));
    const tokens = query.split(/\s+/).map(normal).filter(Boolean);
    const selection = Object.fromEntries(Object.entries(exploreFilters)
        .map(([key, filter]) => [key, new Set(filter.selected())]));
    const counts = Object.fromEntries(Object.keys(facetValues).map(key => [key, new Map()]));
    filtered = [];
    for (const row of exploreRows) {
        if (!(exact ? exact.has(row.moleculeId) : tokens.every(token => row.search.includes(token)))
            || (ui.safe.checked && (!row.fields || row.safe !== "Y"))) continue;
        const failures = Object.keys(facetValues).filter(key => key !== "method" && key !== "basis"
            && selection[key].size && !facetValues[key](row).some(value => selection[key].has(String(value))));
        const methods = row.calculations.filter(c => !selection.basis.size || selection.basis.has(c.basis));
        const bases = row.calculations.filter(c => !selection.method.size || selection.method.has(c.method));
        const calculated = (!selection.method.size && !selection.basis.size)
            || row.calculations.some(c => matchesCalculation(c, selection));
        if (!failures.length) {
            if (calculated) filtered.push(row);
            for (const [key, candidates] of [["method", methods.map(c => c.method)], ["basis", bases.map(c => c.basis)]]) {
                for (const value of new Set(candidates)) counts[key].set(value, (counts[key].get(value) ?? 0) + 1);
            }
        }
        if (!calculated || failures.length > 1) continue;
        for (const [key, values] of Object.entries(facetValues)) {
            if (key === "method" || key === "basis" || (failures.length && key !== failures[0])) continue;
            for (const value of values(row)) {
                if (value != null) counts[key].set(String(value), (counts[key].get(String(value)) ?? 0) + 1);
            }
        }
    }
    for (const [key, filter] of Object.entries(exploreFilters)) filter.counts(counts[key]);
    const pages = Math.max(1, Math.ceil(filtered.length / pageSize));
    page = Math.min(page, pages - 1);
    ui.rows.replaceChildren(...filtered.slice(page * pageSize, (page + 1) * pageSize).map(row => {
        const tr = element("tr");
        recordValues(row, selection).forEach((value, index) => {
            const td = element("td");
            if (index === 0) td.append(moleculeLink(row));
            else if (index === 1) td.append(stateButton(row));
            else if (index === 4) td.textContent = displayMethod(value) || "—";
            else if (index >= 6 && index <= 8) td.textContent = energyText(row, value);
            else td.textContent = typeof value === "number" ? fixed(value) : value || "—";
            tr.append(td);
        });
        return tr;
    }));
    ui.status.textContent = `${filtered.length.toLocaleString()} of ${exploreRows.length.toLocaleString()} records`;
    ui.page.textContent = filtered.length ? `Page ${page + 1} of ${pages}` : "No matching records";
    ui.prev.disabled = page === 0;
    ui.next.disabled = page + 1 >= pages;
    ui.export.disabled = !filtered.length;
}

ui.export.addEventListener("click", () => {
    const selection = Object.fromEntries(Object.entries(exploreFilters)
        .map(([key, filter]) => [key, new Set(filter.selected())]));
    downloadCsv("explore", [[...columns, "State ID", "Source JSON", "QUESTDB commit"],
        ...filtered.flatMap(row => {
            const values = recordValues(row, selection);
            const extras = [row.stateId, sourceLink(row.source), manifest.revision];
            if (!row.fields || (!selection.method.size && !selection.basis.size)) return [[...values, ...extras]];
            return row.calculations.filter(c => matchesCalculation(c, selection))
                .map(c => [...values.slice(0, 4), c.method, c.basis, c.energy, ...values.slice(7), ...extras]);
        })]);
});

function calculationSources(result, row) {
    const sources = result?.source ? (Array.isArray(result.source) ? result.source : [result.source]) : [{path: row.source}];
    return sources.map(source => sourceLink(source.path ?? source)).join(" | ");
}

function energyMatrix(row, calculations) {
    const methods = sorted(calculations.map(entry => entry.method));
    const bases = sorted(calculations.map(entry => entry.basis));
    const table = element("table");
    const head = element("thead");
    const header = element("tr");
    for (const title of ["Method", ...bases]) {
        const th = element("th", title);
        th.scope = "col";
        header.append(th);
    }
    head.append(header);
    const body = element("tbody");
    for (const method of methods) {
        const tr = element("tr");
        tr.append(element("td", displayMethod(method)));
        for (const basis of bases) {
            const result = calculations.find(entry => entry.method === method && entry.basis === basis);
            const cell = element("td", energyText(row, result?.energy));
            if (result?.source) {
                const sources = Array.isArray(result.source) ? result.source : [result.source];
                const link = element("a", energyText(row, result.energy));
                const first = sources[0];
                link.href = sourceLink(first.path ?? first);
                if (first.cell) link.title = sources.map(source => `${source.sheet}, ${source.cell}`).join("\n");
                cell.replaceChildren(link);
            }
            tr.append(cell);
        }
        body.append(tr);
    }
    table.append(head, body);
    const wrapper = element("div");
    wrapper.className = "table-wrap compact-table";
    wrapper.tabIndex = 0;
    wrapper.append(table);
    return wrapper;
}

function multireferenceTable(row, entries) {
    const wrapper = element("div");
    wrapper.className = "table-wrap compact-table";
    wrapper.tabIndex = 0;
    const table = element("table");
    const head = element("thead"), header = element("tr");
    for (const label of ["Method", "Basis", "Energy (eV)", "Source settings", "Source relationship"]) {
        const th = element("th", label); th.scope = "col"; header.append(th);
    }
    head.append(header);
    const body = element("tbody");
    const relations = {
        curated_value_corroborated: "Curated value corroborated",
        same_value_distinct_source_settings: "Same value, source settings",
        rounded_historical_value: "More precise source value",
        source_alternative: "Alternative source value",
        additional_source_calculation: "Additional source calculation",
    };
    for (const entry of entries) {
        const tr = element("tr");
        const s = entry.settings ?? {};
        const details = [
            s.active_space_source_text?.length ? "Active space: " + s.active_space_source_text.join("; ") :
                s.active_space ? "Active space: (" + s.active_space.electrons + "e, " + s.active_space.orbitals + "o)" : null,
            s.state_average_source_text?.length ? "State average: " + s.state_average_source_text.join("; ") : null,
            Number.isInteger(s.frozen_core_orbitals) ? s.frozen_core_orbitals + " frozen core orbitals" : null,
            Number.isFinite(s.level_shift_hartree) ? "Level shift: " + s.level_shift_hartree + " Eh" : null,
            Number.isFinite(s.ipea_shift_hartree) ? "IPEA: " + s.ipea_shift_hartree + " Eh" :
                s.ipea_enabled === true ? "IPEA enabled" : null,
        ].filter(Boolean).join(" · ");
        const link = element("a", energyText(row, entry.energy));
        link.href = sourceLink(entry.source.path);
        link.title = "Table " + entry.source.table + ", row " + entry.source.row + ", column " + entry.source.column +
            ", variant " + (entry.source.source_variant ?? 1);
        const energy = element("td"); energy.append(link);
        tr.append(element("td", displayMethod(entry.method)), element("td", entry.basis), energy,
            element("td", details || "See source"), element("td", relations[entry.relationship] ?? entry.relationship));
        body.append(tr);
    }
    table.append(head,body); wrapper.append(table); return wrapper;
}

let detailGeneration = 0;
async function showDetails(row, benchmarkFields = null) {
    const generation = ++detailGeneration;
    loadStateProperties(row, generation);
    ui["detail-title"].replaceChildren(moleculeLabel(row), " · ", stateLabel(row.displayStateLabel ?? row.electronicStateLabel ?? row.coreTarget?.orbital_label ?? row.state.trim()));
    if (row.root || row.occurrence > 1) ui["detail-title"].append(` #${row.root ?? row.occurrence}`);
    ui["detail-source"].href = sourceLink(row.source);
    const paper = byId("detail-paper");
    paper.textContent = row.paper ? "Collection reference" : "Unpublished data";
    if (row.paper) paper.href = `https://doi.org/${row.paper}`;
    else paper.removeAttribute("href");
    byId("detail-molecule").href = moleculeLink(row).href;
    const ref = byId("detail-reference");
    const matrix = byId("detail-matrix");
    const entries = row.fields ? {
        ...row.fields,
        ...Object.fromEntries(["TBE/AVTZ", "TBE/AVQZ"]
            .filter(field => Number.isFinite(row.fields[field]))
            .map(field => [field, energyText(row, row.fields[field])])),
        ...Object.fromEntries(row.curatedCalculations.map(result => [displayMethod(result.field), energyText(row, result.energy)])),
    } : {
        "Source state": row.state,
        ...(row.coreTarget ? {"Ionized element": row.coreTarget.element, "Atomic orbital character": row.coreTarget.atomic_shell,
            "Source site": row.coreTarget.source_site, "HF molecular orbital index": row.coreTarget.hf_orbital_index,
            "Site assignment": row.coreTarget.assignment_ambiguous ? "Ambiguous; see source provenance" : "Source-assigned",
            "Target provenance": row.coreTarget.provenance} : {}),
        ...(row.stateDescription ? {"Electronic state": stateOptionText(row.electronicStateLabel),
            "Dominant configuration": row.stateDescription.configuration.label,
            "Assignment source": `10.1021/acs.jctc.4c00216, Table ${row.stateDescription.source.published_table}`,
            ...(row.stateDescription.source_label_review_notes.length ? {"Source label review": row.stateDescription.source_label_review_notes.join(" ")} : {})} : {}), Method: displayMethod(row.method), Basis: normalizedBasis(row.basis), Root: row.root,
        "Energy (eV)": energyText(row, row.energy), Z: row.weight, "Uncertainty (eV)": row.uncertainty,
    };
    function fieldsList(fields) {
        return Object.entries(fields).flatMap(([key, value]) => [element("dt", key), element("dd", value ?? "—")]);
    }
    ui["detail-fields"].replaceChildren(...fieldsList(entries));
    ui["detail-fields"].parentElement.open = false;
    ref.replaceChildren();
    if (row.collection === "core_IPs") {
        ref.append(element("p", "The evGF2@HF and qsGF2 core-IP data use SRG regularization with flow parameter s = 1. The evGW@HF and qsGW core-IP data use s = 500."));
    }
    matrix.textContent = "Loading calculated energies…";
    showGeometryLinks(row, byId("detail-geometries"));
    if (!ui.detail.open) ui.detail.showModal();
    const section = element("dl");
    if (benchmarkFields) section.append(...fieldsList(benchmarkFields));
    if (row.fields) {
        section.append(...fieldsList({
            [`${referenceLabel("TBE/AVTZ")} (eV)`]: energyText(row, row.energy), "Reference method": row.fields.Method ?? row.fields["Method (all in RO)"],
            ...(Number.isFinite(row.referenceQZ) ? {[`${referenceLabel("TBE/AVQZ")} (eV)`]: energyText(row, row.referenceQZ),
                "Basis correction method": row.fields["Corr. Method"]} : {}),
            "Reliability": row.safe === "Y" ? "Safe (~50 meV)" : row.safe === "N" ? "Flagged by the dataset" : "Unreported",
            ...(row.fields["Special ?"] ? {"Source annotation": String(row.fields["Special ?"]).split(/\s+/)
                .map(code => ({FL: "Fluorescence", PD: "Partial double excitation", GD: "Genuine double excitation",
                    wCT: "Weak charge transfer", sCT: "Strong charge transfer"})[code] ?? code).join(" · ")} : {}),
            ...(row.strengthSource ? {[row.strengthSource]: row.strength} : {}),
        }));
    }
    if (section.children.length) ref.append(section);
    for (const revision of row.revisions ?? []) {
        const link = element("a", "Source correction");
        link.href = `${manifest.repository}/commit/${revision.commit}`;
        const name = referenceLabel(revision.field === "energy" ? "TBE/AVTZ" : "TBE/AVQZ");
        const note = element("p", `${name} changed from ${energyText(row, revision.previous)} to ${energyText(row, revision.value)} eV. ${revision.reason} `);
        note.append(link);
        ref.append(note);
    }
    try {
        const fullRow = row.fields ? (await loadDetailedCollection(row.collection)).find(entry => entry.stateId === row.stateId) : row;
        const values = row.fields ? computations(fullRow) : (await loadCollection(row.collection))
            .filter(entry => entry.stateId === row.stateId);
        if (generation !== detailGeneration) return;
        if (row.fields && fullRow.additionalReferences?.length) {
            const fields = element("dl");
            fields.append(...fieldsList(Object.fromEntries(fullRow.additionalReferences.map(item => [
                `TBE / ${item.basis} (eV)`, energyText(row, item.energy),
            ]))));
            ref.append(fields);
        }
        if (!row.fields) {
            const references = values.filter(entry => entry.method === "sCI");
            if (references.length) {
                const fields = element("dl");
                fields.append(...fieldsList(Object.fromEntries(references.map(entry => [
                    `sCI · ${entry.basis} (eV)`, energyText(row, entry.energy)
                    + (Number.isFinite(entry.uncertainty) ? ` ± ${fixed(entry.uncertainty)}` : ""),
                ]))));
                ref.append(fields);
            }
        }
        matrix.replaceChildren();
        if (values.length) {
            matrix.append(element("h3", "Calculated energies (eV)"), energyMatrix(row, values));
        }
        if (fullRow.multireference?.length) {
            matrix.append(element("h3", "Multireference source calculations"),
                element("p", "Source precision and alternative active spaces are retained here. Alternative values are not substituted into the primary benchmark."),
                multireferenceTable(row, fullRow.multireference));
        }
    } catch (error) {
        if (generation === detailGeneration) matrix.textContent = error.message;
    }
}

byId("detail-molecule").addEventListener("click", () => ui.detail.close());
for (const [control, event] of [[ui.query, "input"], [ui.safe, "change"]]) {
    control.addEventListener(event, () => { page = 0; renderExplore(); });
}
ui.prev.addEventListener("click", () => { page--; renderExplore(); });
ui.next.addEventListener("click", () => { page++; renderExplore(); });

function loadExplore() {
    if (explorePromise) return explorePromise;
    ui.error.hidden = true;
    ui.status.textContent = "Loading data…";
    explorePromise = (async () => {
        const [molecules, ...data] = await Promise.all([
            loadMolecules(), ...manifest.collections.map(item => loadDetailedCollection(item.id)),
        ]);
        for (const molecule of Object.values(molecules)) {
            for (const alias of [molecule.name, molecule.formula, ...molecule.aliases]) {
                const key = moleculeSearchKey(alias);
                if (!key) continue;
                if (!moleculeSearch.has(key)) moleculeSearch.set(key, new Set());
                moleculeSearch.get(key).add(molecule.id);
            }
        }
        exploreRows = data.flat().sort((a, b) => alphabetical.compare(a.name, b.name)).map(row => ({
            ...row, calculations: computations(row),
            search: normal([systemText(row), row.state, row.electronicStateLabel, row.stateDescription?.configuration.label, row.coreTarget?.orbital_label, row.type, row.source, row.method, displayMethod(row.method),
                ...molecules[row.moleculeId].aliases].join(" ")),
        }));
        for (const [key, values] of Object.entries(facetValues)) {
            const choices = key === "collection" ? manifest.collections.map(c => c.id)
                : sorted(exploreRows.flatMap(values));
            exploreFilters[key].options(choices, facetFormats[key]);
        }
        const header = element("tr");
        for (const column of columns) {
            const th = element("th", column);
            th.scope = "col";
            header.append(th);
        }
        ui.head.append(header);
        exploreReady = true;
        renderExplore();
    })().catch(error => {
        explorePromise = null;
        ui.error.hidden = false;
        ui.status.textContent = "";
        showLoadError(ui.error, `Could not load the Explorer. ${error.message}`, loadExplore);
    });
    return explorePromise;
}

function init() {
    try {
        manifest = JSON.parse(byId("site-manifest").textContent);
        ui.safe.checked = false;
        const revision = element("a", manifest.revision.slice(0, 7));
        revision.href = `${manifest.repository}/commit/${manifest.revision}`;
        ui.snapshot.replaceChildren(
            `${manifest.neutralStates.toLocaleString()} neutral states · ${manifest.chargedStates.toLocaleString()} charged states · ${manifest.collections.length} collections · ${manifest.date.slice(0, 10)} · `, revision
        );
        for (const link of document.querySelectorAll("[data-source]")) {
            link.href = sourceLink(link.dataset.source, "tree");
        }
        for (const pack of manifest.benchmarkPacks) {
            const li = element("li");
            const title = element("strong", pack.name);
            const details = element("small", `${pack.count} states · ${pack.geometries} XYZ · ${pack.reference}`);
            if (pack.pendingGeometries) details.append(` · ${pack.pendingGeometries} additional states await corrected geometries (listed in ZIP)`);
            const link = element("a", "Download ZIP");
            link.href = snapshotUrl(pack.file);
            link.download = "";
            link.setAttribute("aria-label", `Download ${pack.name} benchmark ZIP`);
            const text = element("span");
            text.append(title, details);
            li.append(text, link);
            byId(`packs-${pack.kind}`).append(li);
        }
        document.dispatchEvent(new Event("quest-ready"));
    } catch (error) {
        const message = "Could not start QUESTDB. Reload the page to try again.";
        ui.error.hidden = false;
        ui.error.textContent = message;
        ui.status.textContent = "";
        byId("bench-status").textContent = message;
        byId("geometry-count").textContent = message;
        byId("molecule-states").textContent = message;
    }
}

document.addEventListener("DOMContentLoaded", init, {once: true});
