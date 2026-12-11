"""Normalize reviewed flat group property tables for the interactive source view.

Keep the original source tables in the published archive. The projection never
infers a canonical QUEST state, merges differing geometry contexts, or treats
flagged alternative source values as benchmark statistics.
"""
import math

def number(cell):
    if cell is None or cell in ("", "-", "–", "—"):
        return None, None
    text = cell.get("printed_value",cell.get("estimate")) if isinstance(cell,dict) else cell
    if text is None:
        return None,None
    try:
        value=float(text)
    except (ValueError,TypeError):
        return None,str(text)
    return (value if math.isfinite(value) else None), str(text)


def add(record, item):
    key=lambda x:(x["method"],x["basis"],x["observable"],x.get("gauge"),x.get("settings",{}).get("orbital_response"))
    prior=[x for x in record["results"] if key(x)==key(item)]
    if not prior:
        record["results"].append(item)
        return
    old,=prior
    citation=dict(item["source"],printed_value=item["printed_value"])
    if old["value"]==item["value"] and old["printed_value"]==item["printed_value"]:
        old.setdefault("additional_sources",[]).append(citation)
        if item.get("excluded_from_statistics"):
            old["excluded_from_statistics"]=True
            old["flags"]=list(dict.fromkeys(old.get("flags",[])+item.get("flags",[])))
    else:
        old.setdefault("reported_alternatives",[]).append(dict(citation,value=item["value"]))
        old["excluded_from_statistics"]=True
        old.setdefault("flags",[]).append("differing_source_values")


def tpa_view(data):
    tables={t["table"]:t for t in data["tables"]}
    records={}
    for table in data["tables"]:
        for row in table["rows"]:
            k=(row["geometry_id"],row["state"].replace("′′","″"))
            record=records.setdefault(k,dict(id="tpa-"+str(len(records)+1),molecule=row["molecule"],
                                             stateLabel=k[1],geometry_id=k[0],geometry_label="GS geometry",results=[]))
            for j,(column,cell) in enumerate(zip(table["columns"],row["values"],strict=True),1):
                source=dict(table=f"Table {table['table']}" if isinstance(table["table"],int) else table["table"],
                            table_row=row["table_row"],value_column=j,
                            pdf_page=row.get("pdf_page",table.get("journal_page")),
                            doi=data["publication_doi"] if table["source"]=="main_article" else data["supplement_doi"])
                if isinstance(cell,dict) and "same_as" in cell:
                    # Resolve only the explicitly validated same_as locator.
                    link=cell["same_as"]; other=tables[link["table"]]
                    cell=other["rows"][link["table_row"]-1]["values"][link["value_column"]-1]
                value,printed=number(cell)
                if printed is None:continue
                item={**column,"observable":"two_photon_transition_strength" if column["observable"]=="strength" else column["observable"],
                      "basis":column["basis"].replace("6-31+G(d)","6-31+G*"),
                      "value":value,"printed_value":printed,"source":source}
                if item["observable"]=="two_photon_transition_strength":
                    item["gauge"]=column.get("gauge","unreported")
                flags=list(cell.get("flags",[])) if isinstance(cell,dict) else []
                if isinstance(cell,dict) and cell.get("status"):
                    flags.append(cell["status"])
                if table.get("analysis_exclusion"):
                    flags.append(table["analysis_exclusion"])
                if flags:
                    item["flags"]=flags
                    item["excluded_from_statistics"]=True
                add(record,item)
    # Exclusion-table components remain selectable as source-only records, never
    # as additional observations of the ordinary source-state row.
    for exclusion in data["exclusions"]:
        for row in exclusion["rows"]:
            rec=dict(id=f"tpa-excluded-{exclusion['table']}-{row['table_row']}",molecule=row["molecule"],
                     stateLabel=row["state"],geometry_id=row["geometry_id"],geometry_label="GS geometry",
                     results=[],source_exclusion=exclusion["reason"])
            for field,observable,unit in (("energy","energy","eV"),("value","two_photon_transition_strength","au")):
                value,printed=number(row.get(field))
                if printed is None:continue
                item=dict(method=row["method"],basis=row["basis"].replace("6-31+G(d)","6-31+G*"),
                          observable=observable,unit=unit,value=value,printed_value=printed,
                          excluded_from_statistics=True,flags=[exclusion["reason"]],
                          source=dict(table=exclusion["table"],pdf_page=exclusion["pdf_page"],table_row=row["table_row"],doi=data["supplement_doi"]))
                if observable=="two_photon_transition_strength":item["gauge"]="unreported"
                rec["results"].append(item)
            records[("exclusion",rec["id"])]=rec
    # The published method statistics concern single excitations with sufficiently
    # strong references. These state-by-state comparisons do not infer mixed sums.
    for rec in records.values():
        weight=next((r["value"] for r in rec["results"] if r["observable"]=="singles_weight" and r["method"]=="Q-CC3"),None)
        ref=next((r["value"] for r in rec["results"] if r["observable"]=="two_photon_transition_strength" and r["method"]=="Q-CC3" and r["basis"]=="aug-cc-pVDZ"),None)
        for result in rec["results"]:
            if result["observable"]=="two_photon_transition_strength" and (weight is None or weight<80 or ref is None or ref<3):
                result["excluded_from_statistics"]=True
                result.setdefault("flags",[]).append("outside_direct_comparison_scope")
    return {**data,"default_observable":"two_photon_transition_strength","preferred_calculation":["Q-CC3","aug-cc-pVDZ"],
            "source":dict(publication_doi=data["publication_doi"],supplement_doi=data["supplement_doi"],
                          reference_method="Q-CC3",reference_basis="aug-cc-pVDZ",
                          reference_gauge_policy="length_reference_for_all_gauges",
                          comparison_scope="Direct comparisons only; flagged or excluded source rows and inferred mixed-state sums are not counted."),
            "records":list(records.values())}


def chrayteh_view(data):
    records={}
    for table in data["tables"]:
        for row_index,row in enumerate(table["rows"]+[table["tbe"],table["cbs"]],1):
            for col_index,(column,cell) in enumerate(zip(table["columns"],row["values"],strict=True),1):
                k=(column["geometry_id"],column["symmetry"],column["occurrence"])
                rec=records.setdefault(k,dict(id=f"chrayteh-{len(records)+1}",molecule=column["molecule"],
                    stateLabel=column["symmetry"] if column["symmetry"]=="GS" else str(column["occurrence"])+column["symmetry"],
                    geometry_id=column["geometry_id"],geometry_label=column["geometry"]+" geometry",results=[]))
                value,printed=number(cell)
                if printed is None:continue
                observable=column["observable"]
                if observable=="vertical_excitation_energy":observable="energy"
                elif observable in ("ground_state_dipole","excited_state_dipole"):
                    observable="dipole_moment_magnitude" if column.get("representation")=="magnitude" else "dipole_moment"
                source=dict(table=f"Table {table['table']}, part {table['part']}",pdf_page=row.get("pdf_page",table["pdf_page"]),
                            table_row=row_index,value_column=col_index,doi=data["publication_doi"])
                item=dict(method=row["method"],basis=row["basis"].replace("6-31+G(d)","6-31+G*"),observable=observable,
                          unit=column["unit"],value=value,printed_value=printed,source=source)
                if column.get("orbital_response"):
                    item["settings"]={"orbital_response":column["orbital_response"]}
                if column.get("gauge"):
                    item["gauge"]=column["gauge"]
                if isinstance(cell,dict):
                    if "uncertainty" in cell:
                        item["uncertainty"]=float(cell["uncertainty"])
                        item["printed_value"]=f"{printed} ± {cell['uncertainty']}"
                    if cell.get("status"):
                        item["flags"]=[cell["status"]];item["excluded_from_statistics"]=True
                add(rec,item)
    return {**data,"default_observable":"oscillator_strength","preferred_calculation":["CCSD","aug-cc-pVTZ"],
            "source":dict(publication_doi=data["publication_doi"],supplement_doi=data["publication_doi"],
                          reference_method="TBE",reference_basis="aug-cc-pVTZ",
                          comparison_scope="Source geometry and state occurrence; CBS values with reported table/prose disagreements are shown but not included in statistics."),
            "records":list(records.values())}

def no_reference(data, records, default, preferred=None):
    view={**data,"default_observable":default,
          "source":{**data.get("source",{}),"publication_doi":data.get("publication_doi",data.get("source",{}).get("publication_doi")),
                    "supplement_doi":data.get("supplement_doi",data.get("source",{}).get("supplement_doi")),
                    "comparison_enabled":False,
                    "comparison_scope":"Source calculations and settings; no automatic reference or pooled benchmark statistics."},
          "records":list(records.values())}
    if preferred:view["preferred_calculation"]=preferred
    return view


def software_view(data):
    records={}
    for table in data["tables"]:
        for n,row in enumerate(table["rows"],1):
            rec=dict(id=f"software-{table['table']}-{n}",molecule=row["molecule"],geometry_id=row["geometry_id"],
                     geometry_label="GS geometry",stateLabel=row.get("source_state_label","GS"),
                     source_occurrence=row.get("source_symmetry_occurrence"),results=[])
            for col,(column,cell) in enumerate(zip(table["columns"],row["values"],strict=True),1):
                value,printed=number(cell)
                if printed is None:continue
                method=column["method"]+" ["+column["software"]+"]"
                item=dict(method=method,basis=table["basis"],value=value,printed_value=printed,unit=table["unit"],
                          observable="dipole_moment_magnitude" if row.get("representation")=="magnitude" else "dipole_moment",
                          source=dict(table=table["table"],pdf_page=table["pdf_page"],table_row=n,value_column=col,
                                      doi=data["supplement_doi"]),settings={"software":column["software"]})
                rec["results"].append(item)
            records[rec["id"]]=rec
    return no_reference(data,records,"dipole_moment")


def chrayteh_supplement_view(data):
    records={}
    geometries={g["id"]:g for g in data["geometries"]}
    for table in data["tables"]:
        for n,row in enumerate(table["rows"],1):
            for j,(column,cell) in enumerate(zip(table["columns"],row["values"],strict=True),1):
                value,printed=number(cell)
                if printed is None:continue
                software=column.get("software")
                method=column.get("method",row.get("method"))
                if software:method+=" ["+software+"]"
                if column.get("core_correlation"):method+=" ["+column["core_correlation"]+"]"
                geo=column.get("geometry_id",row.get("geometry_id"))
                state=column.get("state",row.get("source_state_label"))
                occ=row.get("source_symmetry_occurrence")
                molecule=row.get("molecule",table.get("molecule"))
                key=(table["table"],geo,state,occ)
                rec=records.setdefault(key,dict(id=f"chrayteh-si-{len(records)+1}",molecule=molecule,
                    geometry_id=geo,stateLabel=state,source_occurrence=occ,
                    geometry_label=geometries[geo]["geometry_label"]+" geometry",results=[]))
                obs=column.get("observable",table.get("observable"))
                if obs=="vertical_excitation_energy":obs="energy"
                elif obs in ("ground_state_dipole","excited_state_dipole"):obs="dipole_moment"
                item=dict(method=method,basis=column.get("basis",row.get("basis",table.get("basis"))).replace("6-31+G(d)","6-31+G*"),
                          observable=obs,unit=column.get("unit",table.get("unit")),value=value,printed_value=printed,
                          source=dict(table=table["table"],pdf_page=table["pdf_page"],table_row=n,value_column=j,doi=data["supplement_doi"]))
                gauge=column.get("gauge",table.get("gauge"))
                if gauge:item["gauge"]=gauge
                settings={k:column[k] for k in ("orbital_response","core_correlation","software") if k in column}
                if settings:item["settings"]=settings
                add(rec,item)
    return no_reference(data,records,"oscillator_strength")


def construction_view(data, datasets):
    """Expose explicitly linked repeated cells and the independent CASPT2 rows."""
    records={}
    doi=data["source"]["supplement_doi"]
    for table in data["tables"]:
        for n,row in enumerate(table["rows"],1):
            for j,(column,cell) in enumerate(zip(table["columns"],row["cells"],strict=True),1):
                if cell is None:continue
                key=(table["table"],column["state"],column["occurrence"])
                rec=records.setdefault(key,dict(id=f"construction-{len(records)+1}",molecule=table["molecule"],
                    stateLabel=column["state"],source_occurrence=column["occurrence"],geometry_id=table["geometry_id"],
                    geometry_label="GS geometry",results=[]))
                source=dict(table=table["table"],pdf_page=table["pdf_page"],table_row=n,value_column=j,doi=doi)
                flags=[]
                if isinstance(cell,dict):
                    kind="same_as" if "same_as" in cell else "compare_with"
                    link=cell[kind]
                    candidate=datasets[link["dataset"]][link["record_id"]]
                    if (candidate["geometry_id"],candidate["source_state_label"],candidate["source_symmetry_occurrence"])!=(table["geometry_id"],column["state"],column["occurrence"]):
                        raise ValueError("Reference-construction source state mismatch")
                    match,=[r for r in candidate["results"] if r["observable"]==column["observable"] and
                            r["source"]["table"]==link["table"] and r["source"]["value_column"]==link["value_column"]]
                    source[kind]=link
                    text=match["printed_value"] if kind=="same_as" else cell["printed_value"]
                    if kind=="compare_with":flags.append("different_reported_source_value")
                else:text=cell
                text=str(text)
                parts=text.split("±")
                value=float(parts[0])
                item=dict(method=row["method"],basis=row["basis"],observable=column["observable"],unit=column["unit"],
                          value=value,printed_value=text,source=source)
                if len(parts)==2:item["uncertainty"]=float(parts[1])
                if column.get("gauge"):item["gauge"]=column["gauge"]
                settings=dict(row.get("settings",{}))
                if "orbital_response" not in settings and column.get("orbital_response"):
                    settings["orbital_response"]=column["orbital_response"]
                if row.get("cell_footnotes"):
                    marker=row["cell_footnotes"][j-1]
                    if marker:
                        settings["active_space_source"]=table["caspt2_active_space_footnotes"][marker]
                        source["active_space_footnote"]=marker
                        if settings["active_space_source"].get("review_status"):flags.append(settings["active_space_source"]["review_status"])
                if settings:item["settings"]=settings
                if flags:item.update(flags=flags,excluded_from_statistics=True)
                add(rec,item)
    return no_reference(data,records,"energy")
