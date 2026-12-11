"use strict";

const propertyCache = new Map();
const statePropertyCache = new Map();
const propertyLevel = result => JSON.stringify([result.method, result.basis, ...(result.settings?.orbital_response ? [result.settings.orbital_response] : [])]);
const propertyNames = {energy: "Excitation energy", oscillator_strength: "Oscillator strength",
    two_photon_transition_strength: "Two-photon transition strength", singles_weight: "Single-excitation weight",
    transition_dipole_moment: "Transition dipole moment", dipole_moment: "Permanent dipole (source signed component or total)", dipole_moment_magnitude: "Permanent dipole magnitude"};
const gaugeResolved = observable => ["oscillator_strength", "two_photon_transition_strength"].includes(observable);
let propertyGeneration = 0;
let activePropertyRows = [];
let activePropertySource;
let activePropertyPreferred;

function propertyRecords(data) {
    if (data.records) return data.records;
    if (data.transitions) return data.transitions;
    return data.molecules.flatMap(molecule => [
        ...molecule.states.map(state => ({id: state.id, molecule: molecule.molecule,
            stateLabel: `${state.label} (${state.kind === "ground_state" ? "GS" : "ES"})`,
            geometry_id: molecule.geometry_id, geometry_label: "GS geometry", results: state.properties})),
        ...molecule.transitions.map(t => ({...t, molecule: molecule.molecule, geometry_label: "GS geometry"})),
    ]);
}

async function openProperties() {
    const generation = ++propertyGeneration;
    const dataset = byId("property-dataset").value;
    if (!propertyCache.has(dataset)) propertyCache.set(dataset,
        json(snapshotUrl(`data/v2/${dataset}.json`)).catch(error => {propertyCache.delete(dataset); throw error;}));
    byId("property-status").textContent = "Loading properties…";
    byId("property-rows").replaceChildren();
    try {
        const data = await propertyCache.get(dataset);
        if (generation !== propertyGeneration) return;
        activePropertySource = data.source;
        activePropertyPreferred = data.preferred_calculation;
        activePropertyRows = propertyRecords(data);
        const names = [...new Set(activePropertyRows.map(t => t.molecule))].sort();
        byId("property-molecule").replaceChildren(option("All molecules", ""), ...names.map(n => option(n, n)));
        const observables = [...new Set(activePropertyRows.flatMap(t => t.results.map(r => r.observable)))];
        byId("property-observable").replaceChildren(...observables.map(name => option(propertyNames[name] ?? name, name)));
        byId("property-observable").value = data.default_observable ?? (dataset === "fci-2023" ? "dipole_moment_magnitude" : "oscillator_strength");
        byId("property-description").textContent = dataset === "naim-2024-two-photon"
            ? "Two-photon strengths for degenerate photons and linear polarization, in atomic units, from the corrected Naim benchmark. Source-local state roots are retained; uncertain assignments, excluded source cells and mixed-state sums are displayed without contributing to direct comparison statistics."
            : dataset === "chrayteh-2021-main"
            ? "Calculated excitation energies, one-photon strengths, and permanent dipoles across the published basis-set series. The aug-cc-pVTZ TBE is the comparison reference; CBS estimates with uncertainties and flagged table/prose disagreements are selectable separately."
            : dataset === "chrayteh-2021-supplement"
            ? "Supplementary code, core-correlation and geometry-specific calculations. Methods and software are kept distinct; no cross-geometry comparison is inferred."
            : dataset === "properties-2021-reference-construction"
            ? "Reference-construction Tables S1–S5, including the original coupled-cluster basis series and CASPT2 active-space variants. Source-linked repeated cells are retained in their source-table context, not counted again in benchmark statistics."
            : dataset === "properties-2021-software-comparisons"
            ? "Signed or magnitude dipole values from the original cross-code comparisons, retaining software and response labels. No automatic cross-code reference is assigned."
            : dataset === "esa-ground-absorption"
            ? "Ground-state absorption from the corrected Širůček supplement. Shared strengths appear in the Sarkar dataset with both citations. Confirmed symmetry-forbidden zeros are omitted."
            : dataset === "properties-2021-excitation-energies"
            ? "Vertical excitation energies from Sarkar et al., Table S6. Errors use the theoretical best estimates printed in the same table. Repeated state symmetries are numbered by their order in the table."
            : dataset === "properties-2021-strengths"
            ? "The Sarkar oscillator-strength benchmark at aug-cc-pVTZ and the water basis study through aug-cc-pV5Z. Errors use the published length-gauge TBE at aug-cc-pVTZ."
            : dataset === "properties-2021-excited-dipoles"
            ? "The Sarkar excited-state dipole benchmark at aug-cc-pVTZ and the water basis study through aug-cc-pV5Z. Orbital-relaxed and unrelaxed values are selectable as signed components or magnitudes. Errors use the TBE at aug-cc-pVTZ."
            : dataset.startsWith("properties-2021")
            ? "The 2021 benchmark at aug-cc-pVTZ. Orbital-relaxed and unrelaxed results stay separate. Original signed dipoles and derived magnitudes are selectable; errors use the selected representation consistently. Oscillator-strength errors use the published length-gauge TBE for every gauge. State occurrences are local to the source tables."
            : dataset === "fci-2023"
            ? "Ground- and excited-state dipole magnitudes, energies, and strengths from the FCI benchmark. Dipoles are in Debye. Parentheses give the source extrapolation-error estimate."
            : "Energies, oscillator strengths, and available transition dipoles from the corrected ESA supplement. State numerals give root order within a symmetry. Signed values follow the source convention.";
        const downloads = [
            ["Dataset JSON", `data/v2/${dataset}.json`],
            ["Molecular JSON archive", "data/v3/QUESTDB-v3.zip"],
            ["Coverage manifest", "data/v3/manifest.json"],
            ["JSON schema", "data/v3/molecule.schema.json"],
            ["ESA source geometries", "downloads/QUESTDB-ESA-geometries.zip"],
            ["Two-photon strengths and geometries", "data/v2/naim-2024-two-photon.json"],
            ["Two-photon source XYZ geometries", "downloads/QUESTDB-TPA-geometries.zip"],
            ["Chrayteh source XYZ geometries", "downloads/QUESTDB-Chrayteh-2021-geometries.zip"],
            ["Two-photon method comparison audit", "data/v2/naim-two-photon-comparison-audit.json"],
            ["FCI source geometries", "downloads/QUESTDB-FCI-geometries.zip"],
            ["2021 property geometries", "downloads/QUESTDB-Properties-2021-geometries.zip"],
            ["FCI geometries and HF energies", "data/v2/fci-geometries.json"],
            ["Chrayteh 2021 basis-set series and references", "data/v2/chrayteh-2021-main.json"],
        ];
        if (dataset.startsWith("properties-2021")) downloads.push(
            ["Reference calculations (Tables S1–S5)", "data/v2/properties-2021-reference-construction.json"],
            ["Water basis studies and source review (Tables S19–S22)", "data/v2/properties-2021-water-s19-s22.json"],
        );
        if (dataset === "properties-2021-ground-dipoles" || dataset === "properties-2021-excited-dipoles") {
            downloads.push(["2021 software comparisons (S8 and S16)", "data/v2/properties-2021-software-comparisons.json"]);
        }
        if (manifest.structured.workbooks) downloads.push(
            ["All workbook cells", "data/QUESTDB-workbook-cells.zip"],
            ["Assignment report", "data/workbook-reconciliation.json"],
            ["Energy consistency report", "data/workbook-energy-conflicts.json"],
        );
        if (dataset === "properties-2021-strengths") {
            downloads.push(["Chrayteh 2021 supplement (S1–S7)", "data/v2/chrayteh-2021-supplement.json"]);
        }
        byId("property-downloads").replaceChildren(...downloads.map(([label, path]) => {
            const link = element("a", label);
            link.href = snapshotUrl(path);
            link.download = "";
            return link;
        }));
        updatePropertyLevels();
    } catch (error) {
        if (generation === propertyGeneration) byId("property-status").textContent = `Properties could not be loaded. ${error.message}`;
    }
}

function updatePropertyLevels() {
    const observable = byId("property-observable").value;
    const levels = [...new Set(activePropertyRows.flatMap(t => t.results.filter(r => r.observable === observable).map(propertyLevel)))];
    byId("property-level").replaceChildren(...levels.map(key => {
        const [method, basis, response] = JSON.parse(key);
        return option(`${displayMethod(method)} / ${basis}${response ? ` · orbital-${response}` : ""}`, key);
    }));
    const dataset = byId("property-dataset").value;
    const preferred = activePropertyPreferred ?? (dataset === "fci-2023" ? ["CCSD", "aug-cc-pVTZ"]
        : [dataset.includes("absorption") ? "LR-CC3" : "QR-CC3", "d-aug-cc-pVTZ"]);
    if (levels.includes(JSON.stringify(preferred))) byId("property-level").value = JSON.stringify(preferred);
    byId("property-gauge-label").hidden = !gaugeResolved(observable);
    updatePropertyGauge();
}

function updatePropertyGauge() {
    const observable = byId("property-observable").value;
    if (gaugeResolved(observable)) {
        const level = byId("property-level").value;
        const previous = byId("property-gauge").value;
        const gauges = [...new Set(activePropertyRows.flatMap(row => row.results
            .filter(r => propertyLevel(r) === level && r.observable === observable && Number.isFinite(r.value))
            .map(r => r.gauge ?? "unreported")))];
        byId("property-gauge").replaceChildren(...gauges.map(gauge => option(gauge === "unreported" ? "Not reported" : gauge[0].toUpperCase() + gauge.slice(1), gauge)));
        if (gauges.includes(previous)) byId("property-gauge").value = previous;
    }
    renderProperties();
}

function renderProperties() {
    const molecule = byId("property-molecule").value;
    const level = byId("property-level").value;
    if (!level) return;
    const [, basis] = JSON.parse(level);
    const observable = byId("property-observable").value;
    const gauge = gaugeResolved(observable) ? byId("property-gauge").value : undefined;
    const dataset = byId("property-dataset").value;
    const leadingIndex = dataset.startsWith("esa-") || dataset === "naim-2024-two-photon" || dataset === "chrayteh-2021-main" ? "root" : "multiplicity";
    const referenceMethod = activePropertySource.reference_method ?? (dataset === "fci-2023" ? "exFCI" : dataset.includes("absorption") ? "LR-CC3" : "QR-CC3");
    const referenceBasis = activePropertySource.reference_basis ?? (dataset === "fci-2023" ? basis : "d-aug-cc-pVTZ");
    const errors = [];
    const rows = [];
    let unit;
    for (const record of activePropertyRows) {
        if (molecule && record.molecule !== molecule) continue;
        const matchesObservable = r => r.observable === observable && (gaugeResolved(observable) ? (r.gauge ?? "unreported") === gauge : r.gauge === gauge);
        const selected = record.results.find(r => propertyLevel(r) === level && matchesObservable(r));
        if (!Number.isFinite(selected?.value) && !(selected?.excluded_from_statistics && selected?.printed_value)) continue;
        unit = selected.unit;
        const reference = activePropertySource.comparison_enabled === false ? null : record.results.find(r => r.method === referenceMethod && r.basis === referenceBasis
            && r.observable === observable && ((gaugeResolved(observable) ? (r.gauge ?? "unreported") === gauge : r.gauge === gauge) || (gaugeResolved(observable)
                && activePropertySource.reference_gauge_policy === "length_reference_for_all_gauges" && r.gauge === "length")));
        const error = Number.isFinite(selected.value) && Number.isFinite(reference?.value) && !selected.excluded_from_statistics && !reference.excluded_from_statistics ? selected.value - reference.value : null;
        if (error !== null) errors.push(error);
        const tr = element("tr");
        const state = element("td");
        if (record.initial_state_label && record.final_state_label) {
            state.append(stateLabel(record.initial_state_label, leadingIndex), " → ", stateLabel(record.final_state_label, leadingIndex));
        } else {
            state.append(stateLabel(record.stateLabel, leadingIndex));
            if (record.source_occurrence > 1) state.append(" (source occurrence " + record.source_occurrence + ")");
        }
        tr.append(element("td", record.molecule), state);
        const geometry = element("td");
        const geometryName = geometryLabel(record.geometry_label);
        if (record.geometry_id && /^(esa-|fci2023-|properties2021-|naim-tpa-|chrayteh2021-)/.test(record.geometry_id)) {
            const link = element("a");
            link.append(geometryName);
            link.href = snapshotUrl(`data/v2/property-geometries/${record.geometry_id}.xyz`);
            link.download = "";
            geometry.append(link);
        } else {
            geometry.append(geometryName);
        }
        tr.append(geometry, element("td", selected.printed_value ?? selected.value.toFixed(3)),
            element("td", reference?.printed_value ?? "—"), element("td", error === null ? "—" : error.toFixed(3)));
        const source = element("td");
        const link = element("a", `${selected.source.table}, p. ${selected.source.pdf_page}`);
        link.href = "https://doi.org/" + (selected.source.doi ?? activePropertySource.supplement_doi);
        source.append(link);
        const supporting = [...(selected.additional_sources ?? []), ...(selected.reported_alternatives ?? [])];
        for (const citation of supporting) {
            const study = citation.supplement_doi && citation.supplement_doi !== activePropertySource.supplement_doi ? " (Širůček et al.)" : "";
            const reported = citation.value === undefined ? "" : ` (reports ${citation.printed_value})`;
            const alternate = element("a", `${citation.table}, p. ${citation.pdf_page}${study}${reported}`);
            alternate.href = "https://doi.org/" + (citation.doi ?? citation.supplement_doi ?? activePropertySource.supplement_doi);
            source.append(" · ", alternate);
        }
        if (selected.settings?.active_space_source) {
            const a=selected.settings.active_space_source;
            source.append(" · Active space (" + a.active_electrons + "e, " + a.active_orbitals + "o)");
        }
        if (selected.flags?.length) source.append(" · Excluded from statistics: " + [...new Set(selected.flags)].map(flag => flag.replaceAll("_", " ")).join("; "));
        tr.append(source);
        rows.push(tr);
    }
    byId("property-rows").replaceChildren(...rows);
    byId("property-value-heading").textContent = `${propertyNames[observable] ?? observable}${unit && unit !== "1" ? ` / ${unit}` : ""}`;
    byId("property-status").textContent = `${rows.length} records${gauge ? `, ${gauge} gauge` : ""}`;
    const mse = errors.length ? errors.reduce((sum, error) => sum + error, 0) / errors.length : null;
    const mae = errors.length ? errors.reduce((sum, error) => sum + Math.abs(error), 0) / errors.length : null;
    const rmse = errors.length ? Math.sqrt(errors.reduce((sum, error) => sum + error ** 2, 0) / errors.length) : null;
    const statistics = errors.length ? `N = ${errors.length}, MSE ${mse.toFixed(3)}, MAE ${mae.toFixed(3)}, RMSE ${rmse.toFixed(3)}${unit && unit !== "1" ? ` ${unit}` : ""}.` : "No matching references available.";
    byId("property-benchmark").textContent = activePropertySource.comparison_enabled === false ? activePropertySource.comparison_scope : `Reference ${referenceMethod}/${referenceBasis}, matched by molecule, state, geometry, and property${activePropertySource.reference_gauge_policy === "length_reference_for_all_gauges" && gauge ? "; published length-gauge " + referenceMethod : gauge ? ", and gauge" : ""}. ${statistics}${activePropertySource.comparison_scope ? " " + activePropertySource.comparison_scope : ""}`;
}

byId("property-dataset").addEventListener("change", openProperties);
byId("property-observable").addEventListener("change", updatePropertyLevels);
byId("property-level").addEventListener("change", updatePropertyGauge);
for (const id of ["property-molecule", "property-gauge"]) byId(id).addEventListener("change", renderProperties);

async function loadStateProperties(row, generation) {
    const panel = byId("detail-properties");
    panel.replaceChildren();
    if (row.propertyRecords?.length) {
        panel.append(element("h3", "Source-linked property records"));
        const links = element("ul");
        for (const record of row.propertyRecords) {
            const li = element("li");
            const link = element("a", record.path.split("/").at(-1));
            link.href = sourceLink(record.path);
            li.append(link, ` · ${record.record_id} · ${record.geometry_id}`);
            links.append(li);
        }
        panel.append(links);
    }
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
                spatial_extent: "Spatial extent (source convention)", computational_symmetry: "Computational symmetry", source_diagnostic: "Source diagnostic", spin_squared: "Spin squared", orbital_assignment: "Orbital assignment"};
            list.append(element("dt", `${labels[item.observable] ?? item.observable}${item.point_group ? ` (${item.point_group})` : ""}${item.component ? ` · component ${item.component}` : ""} · ${displayMethod(item.method) ?? "Unspecified method"}${item.basis ? ` / ${item.basis}` : ""}`));
            const value = element("dd", `${item.value}${item.unit && item.unit !== "1" ? ` ${item.unit}` : ""} `);
            const link = element("a", item.source.cell ? `${item.source.sheet} · ${item.source.cell}` : "Source");
            link.href = sourceLink(item.source.path, "blob", item.sourceRevision);
            value.append(link);
            for (const citation of item.additional_sources ?? []) {
                const alternate = element("a", `${citation.sheet} · ${citation.cell}`);
                alternate.href = sourceLink(citation.path, "blob");
                value.append(" · ", alternate);
            }
            list.append(value);
        }
        panel.append(list);
    } catch (error) {
        if (generation === detailGeneration) panel.append(element("p", `Properties could not be loaded. ${error.message}`));
    }
}
