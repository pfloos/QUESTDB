"use strict";

let propertyPromise;
const statePropertyCache = new Map();
const propertyLevel = result => JSON.stringify([result.method, result.basis]);

async function openProperties() {
    if (!propertyPromise) {
        propertyPromise = json(snapshotUrl("data/v2/esa-ground-geometry.json"))
            .then(data => {
                const names = [...new Set(data.transitions.map(t => t.molecule))].sort();
                byId("property-molecule").replaceChildren(option("All molecules", ""), ...names.map(n => option(n, n)));
                const levels = [...new Set(data.transitions.flatMap(t => t.results.map(propertyLevel)))];
                byId("property-level").replaceChildren(...levels.map(key => {
                    const [method, basis] = JSON.parse(key);
                    return option(`${method} · ${basis}`, key);
                }));
                byId("property-level").value = JSON.stringify(["QR-CC3", "d-aug-cc-pVTZ"]);
                for (const id of ["property-molecule", "property-level", "property-gauge"]) {
                    byId(id).addEventListener("change", () => renderProperties(data));
                }
                const downloads = [
                    ["ESA JSON", "data/v2/esa-ground-geometry.json"],
                    ["Molecular JSON archive", "data/v2/QUESTDB-v2.zip"],
                    ["Coverage manifest", "data/v2/manifest.json"],
                    ["JSON schema", "data/v2/molecule.schema.json"],
                ];
                if (manifest.structured.workbooks) downloads.push(
                    ["All workbook cells", "data/QUESTDB-workbook-cells.zip"],
                    ["Assignment report", "data/workbook-reconciliation.json"],
                );
                byId("property-downloads").replaceChildren(...downloads.map(([label, path]) => {
                    const link = element("a", label);
                    link.href = snapshotUrl(path);
                    link.download = "";
                    return link;
                }));
                return data;
            }).catch(error => {
                propertyPromise = null;
                throw error;
            });
    }
    try {
        renderProperties(await propertyPromise);
    } catch (error) {
        byId("property-status").textContent = `Properties could not be loaded. ${error.message}`;
    }
}

function renderProperties(data) {
    const molecule = byId("property-molecule").value;
    const level = byId("property-level").value;
    const gauge = byId("property-gauge").value;
    const errors = {energy: [], oscillator_strength: []};
    const rows = [];
    for (const transition of data.transitions) {
        if (molecule && transition.molecule !== molecule) continue;
        const selected = transition.results.filter(r => propertyLevel(r) === level);
        const energy = selected.find(r => r.observable === "energy");
        const strength = selected.find(r => r.observable === "oscillator_strength" && r.gauge === gauge);
        if (![energy, strength].some(r => Number.isFinite(r?.value))) continue;
        const tr = element("tr");
        for (const text of [transition.molecule, transition.initial_state_label, transition.final_state_label,
            energy?.printed_value ?? "—", strength?.printed_value ?? "—"]) tr.append(element("td", text));
        const origin = strength?.source ?? energy.source;
        const td = element("td");
        const link = element("a", `${origin.table} · p. ${origin.pdf_page}`);
        link.href = `https://doi.org/${data.source.supplement_doi}`;
        td.append(link);
        tr.append(td);
        rows.push(tr);
        for (const result of [energy, strength]) {
            if (!Number.isFinite(result?.value)) continue;
            const reference = transition.results.find(r => r.method === "QR-CC3" && r.basis === "d-aug-cc-pVTZ"
                && r.observable === result.observable && r.gauge === result.gauge);
            if (Number.isFinite(reference?.value)) errors[result.observable].push(result.value - reference.value);
        }
    }
    byId("property-rows").replaceChildren(...rows);
    byId("property-status").textContent = `${rows.length} transitions · ${gauge} gauge · ground-state geometries`;
    const stats = Object.entries(errors).filter(([, values]) => values.length).map(([name, values]) => {
        const mae = values.reduce((sum, v) => sum + Math.abs(v), 0) / values.length;
        return `${name === "energy" ? "Energy" : "Oscillator strength"} MAE ${mae.toFixed(3)}${name === "energy" ? " eV" : ""} (N = ${values.length})`;
    });
    byId("property-benchmark").textContent = `Reference QR-CC3/d-aug-cc-pVTZ, matched by molecule, state pair, geometry, and gauge. ${stats.join(" · ")}`;
}

async function loadStateProperties(row, generation) {
    const panel = byId("detail-properties");
    panel.replaceChildren();
    if (!manifest.structured?.property_files?.includes(row.collection)) return;
    try {
        if (!statePropertyCache.has(row.collection)) {
            statePropertyCache.set(row.collection, json(snapshotUrl(`data/v2/${row.collection}-properties.json`)).catch(error => {
                statePropertyCache.delete(row.collection);
                throw error;
            }));
        }
        const data = await statePropertyCache.get(row.collection);
        if (generation !== detailGeneration) return;
        const properties = data[row.stateId] ?? [];
        if (!properties.length) return;
        panel.append(element("h3", "Properties and diagnostics"));
        const list = element("dl");
        for (const item of properties) {
            const labels = {oscillator_strength: "Oscillator strength", single_excitation_percent: "Single excitation character",
                spatial_extent: "Spatial extent (source convention)", spin_squared: "Spin squared", orbital_assignment: "Orbital assignment"};
            list.append(element("dt", `${labels[item.observable] ?? item.observable}${item.component ? ` · component ${item.component}` : ""} · ${item.method ?? "Unspecified method"}${item.basis ? ` / ${item.basis}` : ""}`));
            const value = element("dd", `${item.value}${item.unit && item.unit !== "1" ? ` ${item.unit}` : ""} `);
            const link = element("a", item.source.cell ? `${item.source.sheet} · ${item.source.cell}` : "Source");
            link.href = sourceLink(item.source.path);
            value.append(link);
            list.append(value);
        }
        panel.append(list);
    } catch (error) {
        if (generation === detailGeneration) panel.append(element("p", `Properties could not be loaded. ${error.message}`));
    }
}
