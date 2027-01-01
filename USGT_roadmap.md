# USG-Transport FloPy — Package Coverage Reference

This document is the authoritative record of which USG-Transport 2.7 packages
and features are supported in this fork, which are partial, and which are absent.

All entries marked **verified** were cross-referenced against the actual
USG-Transport 2.7.0 Fortran source (`USGT_V_2-7-0_Source_Code/`) in May 2026,
in addition to the I/O manual. Entries without that mark rely on the I/O manual
and/or round-trip testing only.

Stage 5 entries were audited against the USG-Transport 2.8.1 source.
Executables are named only where an entry states them; no executable run is
implied for the others.

---

## Status legend

| Symbol | Meaning |
|--------|---------|
| ✅ Full | Implemented, verified against Fortran source, and round-trip tested |
| ✅ | Implemented and confirmed working, not exhaustively verified against source |
| ⚠️ Partial | Implemented but with known gaps (see Known Gaps section) |
| ❌ | Not implemented |

For USG-T packages, `Full` requires both semantic load/write behavior and
from-scratch programmatic authoring tests. A package that only preserves existing
text is classified as raw/text round-trip, even if it can write a runnable file.

---

## Package coverage table

All packages are listed in USG-T CUNIT array order from `mfusg.f`.

| Package | CUNIT | FloPy class | Status | Fortran file | Notes |
|---------|-------|-------------|--------|--------------|-------|
| BAS6 | `BAS6` | `MfUsgBas` | ✅ Full | `gwf2basu1.f` | All USG-T options load/write tested: UNSTRUCTURED, PRINTTIME, SHOWPROGRESS, DPIN/DPOUT/DPIO, SY-ALL, CONVERGE, plus `RICHARDS_HP` (implies Richards mode) and `IHM [IUIHM]` (Gap §1 resolved). **Verified** O7-B (USG-T 2.8.1 and 2.7.0): with `DPIN` or `DPIO`, `strt` is stored, written and loaded in double precision, as text or as REAL*8 binary records on a negative `DATA(BINARY)` unit; in DISU a binary STRT is loaded only from a negative unit and without the multiplier, as `U1DREL8` reads it. **Verified** O7-C (USG-T 2.8.1 and 2.7.0): without `DPIN` and `DPIO`, a binary STRT layer of a DISU model is written as `U1DREL` reads it, a 44-byte header and REAL*4 values on a negative `DATA(BINARY)` unit with the multiplier applied to the values, and is loaded only from such a unit, without the multiplier; binary data on a positive unit or in an `OPEN/CLOSE (BINARY)` record, which earlier FloPy versions wrote and USG-T does not read, raises a `ValueError` that says how to make the file loadable. XSECTION is not covered. |
| DIS | `DIS` | `MfUsgDis` | ✅ Full | `mfusg.f` | Structured grid discretization. Authored in essentially every synthetic test and loaded in the structured Ex* models. **Verified** G06: stress periods `SS`/`TR`/`TRTOSS stofrac` via `steady` + `trtoss` (Gap §11). |
| DISU | `DISU` | `MfUsgDisU` | ✅ Full | `mfusg.f` | Unstructured grid. Authored/loaded across the suite; `MfUsg.load` leaves `free_format_npl` unset, as upstream FloPy does: every `(FREE)` array record is written on one line, so a per-layer array takes one line per layer and the DISU connection arrays (`ja`, `cl12`, `fahl`) take NJA values on one line (NJA × 10 characters for the integers, NJA × 15 for the reals). USG-T reads these arrays with list-directed input (`utl7u1.f`, U1DREL/U1DINT and the NJA wrappers). To get short lines again, set `m.free_format_npl = 10` after loading; the DISU `top` and `bot` arrays are written with a Fortran format and keep one layer per line either way. Covered by `autotest/test_usg.py` (`test_free_format_npl`) and, with the engine, by `autotest/test_usgt_free_format_npl.py`: three DISU examples written both ways give identical heads and concentrations, the longest line being 2 099 760 characters. Longer lines were not run with the executables that CI installs. **Verified** G06: stress periods `SS`/`TR`/`TRTOSS stofrac` via `steady` + `trtoss` (Gap §11). O8-A: with `IDSYMRD=1`, IVC is built, written and loaded with NJAGS = (NJAG − NODES)/2 values, like CL1, CL2 and FAHL, in the order USG-T reads them (k-th upper-triangle connection, m > n, node by node in the order of JA); the docstring gives the rule for writing the same model with `IDSYMRD=0`, and FloPy does not convert between the two forms. USG-T 2.7.0 and 2.8.1 read the symmetric arrays wrongly when CLN, or GNC with ISYMGNCn = 0, enlarge the matrix (wrong heads without a message, or an abort): `write_file` raises `NotImplementedError` (a protection, not support) and `load` warns. The check is made when the DISU file is written. Covered by `autotest/test_usgt_disu_idsymrd.py`: hand-written files = FloPy files; with local USG-T 2.8.1 and 2.7.0 builds, each `IDSYMRD=1` file gives the heads of its `IDSYMRD=0` twin, also when FloPy loads and writes it or builds it, plus sensitivity controls. **Verified** |
| BCF6 | `BCF6` | `MfUsgBcf` | ✅ | `gwf2bcf-lpf-u1.f` | TABRICH items 1c (`IUZONTAB`) and 1d (`RETCRVS`, shape `(nuzones, nutabrows, 3)` = caphead/saturation/relperm) now authored/loaded/written; incomplete TABRICH write fails explicitly. See Gap §2 (resolved). Stage 5.02-B2 (checked against USG-T 2.8.1 `READBCF`/`SGWF2BCFU1S`/`SGWF2BCFU1G`): LAYCON codes `10*INTERCELLT+LAYCON` written as one integer (free) or `40I2` (fixed, 40 per line); fixed-format item 1 written and loaded with `I10,F10.3,I10,F10.3,4I10` (IKCFLAG only on DISU; F10.3 reals written with a decimal point in the mantissa, e.g. `-1.E+30`, because an exponent alone keeps the three implied decimals, and read with the same rule; checked against an F10.3 read compiled with gfortran and the USG-T listing echo), values checked to fit before the file is opened; fixed-format files with header options are rejected; TRPY only with `IKCFLAG=0`, DISU ANGLEX on `IHANISO`, connection array for any `IKCFLAG!=0`, IKCFLAG treated as 0 on structured grids; SF2, TRAN/HY and WETDRY follow the effective LAYCON (BAS `RICHARDS`/`RICHARDS_HP` promotion); new optional `alpha`/`beta`/`sr`/`brook`/`bp` arrays (appended to the signature); KV for every layer with `IKVFLAG!=0`; `write_file(f=handle)` leaves the handle open. Tests: writer order, hand-written loads (free/fixed, `OPEN/CLOSE` + shared `EXTERNAL`), round-trips, executable comparisons with sensitivity controls, and Ex3/Ex4/Ex8 rewrite = original heads. ANGLEX and KSAT have NJAGS values with DISU `IDSYMRD=1` (O8-A). Not Full: option detection when loading fixed-format files, free-format header precision, and the engine abort seen with transient BCF models whose only convertible layers are LAYCON 5 (cause not isolated). **Verified** |
| LPF | `LPF` | `MfUsgLpf` | ✅ | `gwf2bcf-lpf-u1.f` | TABRICH 1c/1d implemented (RETCRVS replaces per-layer alpha/beta/sr/brook, which are skipped under TABRICH); parse bug fixed (nutabrows token, int cast). Stage 5.02-B1 (checked against USG-T 2.8.1 `READLPF`/`SGWF2LPFU1S`/`SGWF2LPFU1G`): Richards arrays follow the effective LAYCON (=5, with BAS `RICHARDS`/`RICHARDS_HP` promoting convertible layers) instead of every layer; `WETDRY` is loaded whenever `LAYWET!=0`; `VKCB`/`WETDRY` are written in steady-state models; `SY` uses `LAYTYP` after the `THICKSTRT` reset; the DISU connection array is written/loaded for any `IKCFLAG!=0`; item 7 is present when any `LAYWET!=0`; `write_file(f=handle)` works and leaves the handle open. Tests: writer order, hand-written loads (incl. `OPEN/CLOSE` + shared `EXTERNAL`), round-trips, and executable comparisons (FloPy-written = hand-written, with sensitivity controls). ANGLEX and KSAT have NJAGS values with DISU `IDSYMRD=1` (O8-A). Not Full: LPF named parameters (`NPLPF`) are not audited. **Verified** |
| SMS | `SMS` | `MfUsgSms` | ⚠️ Partial | `glo2sms-u1.f` | Records 1a/1b, item 2, XMD and PCGU. G04: SHIFT and the other record 1b options kept in any case, NUMTRACK=0 records, URWORD REAL syntax and REAL-preserving output (Gap §12). **O11-A (USG-T 2.8.1):** `STRESSPERIODSETTINGS` with its PERIOD blocks is read and written through `stress_period_settings` (`autotest/test_usgt_sms_periods.py`; USG-T 2.7 ignores the option and the blocks). Not supported: the IMS record (LINMETH=5) without a preset, SOLVEROUTPUTFILE (dropped with a warning). |
| OC | `OC` | `MfUsgOc` | ✅ | `glo2basu1.f` (SGWF2BAS7I/J/N) | OC Fullness Card A (Stage 4): from-scratch authoring + round-trip tested for `ATSA`/`NPTIMES`/`NPSTPS`, the `BOOTSTRAPPING` header (now written on the first OC line where USG-T parses it, and preserved on load), per-SP `BOOTSTRAP`/`NOBOOTSTRAP`/`BOOTSTRAPSCALE`/`NOBOOTSTRAPSCALE`, layer-qualified `PRINT`/`SAVE HEAD`/`DRAWDOWN`/`CONC`, `DDREFERENCE`, `SAVE`/`PRINT CONC`/`BUDGET`, `COMPACT BUDGET AUX`. **Stage 4.7B: `ATSA` adaptive time-stepping is now exe-verified** (a transient model with `MfUsgOc(atsa=1)` runs under USG-T 2.7 and reaches the analytical gradient; the Fortran overrides `NSTP` and uses built-in ATS constants). Kept `✅` not `Full` — explicit gaps: `SAVE IBOUND` is commented out in USG-T 2.7 (solver rejects it; FloPy preserves the keyword and `check()` warns about it); `FASTFORWARD`/`FASTFORWARDC` and `BOOTSTRAPPING` execution stay **manual tier** (they read GWF/CLN/DDF heads or concentrations from an external prior-run file); numeric-format OC rewrites as words (except the ATS records kept as lines, below). G05: TIMOT read and written as USG-T reads it, ATS parameters kept, numeric ATS records converted, kept as lines or rejected (Gap §13). See `USGT_STAGE4_OC_FULLNESS.md` / `USGT_STAGE4_18_EXE_VERIFICATION.md`. **Stage 5.OC-B1:** the per-period solver words that `SGWF2BAS7N` of USG-T 2.8.1 reads besides MXITER (HCLOSE, BTOL, THETA, AKAPPA, GAMMA, AMOMENTUM, NUMTRACK, BREDUC, RESLIM, TRUNCATEDNEWTONCUTOFF) are kept on load with the text of their value and written back (the last eight were dropped, HCLOSE and BTOL were rounded); `check()` knows them. `COMPACT BUDGET` without `AUX` is kept (`compact_aux`, True by default; the default output is still `COMPACT BUDGET AUX`). A solver word before the first `PERIOD` record, and a record whose first word matches none of the words FloPy handles, raise `ValueError` on load instead of being dropped (the older branches still match by substring, so some words USG-T stops at are not detected). Run with a local USG-T 2.8.1 build (listing echo, heads and budgets equal to a hand-written file) and, for HCLOSE/BTOL and COMPACT BUDGET, with 2.7.0; USG-T 2.7.0 reads HCLOSE, BTOL and MXITER only and stops at the other eight words. Still open: numeric OC (INCODE<0, IHDDFL/ICBCFL), FASTFORWARD/FASTFORWARDC on their own lines, BOOTSTRAPPING as a first word, records before the first PERIOD other than solver words. **O10-A (USG-T 2.8.1 and 2.7.0):** numeric OC with ATS records (ATS1RP) of free-format flow models now loads as words in the cases that used to be refused: a record NPTIMES different from the first line (it only switches TIMOT on or off), a DELTAT capped by TIMOT (written as the cap), a negative NPSTPS (its absolute value), IBOOT/IBOOTSCALE (as `BOOTSTRAP`/`NOBOOTSTRAP` and `BOOTSTRAPSCALE`/`NOBOOTSTRAPSCALE`), `BOOTSTRAPPING` on the first line, INCODE < 0 (the head and drawdown flags of the previous period, also by layer), IHDDFL = 0, ICBCFL = 2 (`COMPACT BUDGET` without `AUX`) and transport columns in the flags of a flow model (ignored). Hand-written numeric files and their FloPy rewrite give the same heads, budgets and time steps with local builds (`autotest/test_usgt_oc_numeric.py`). Numeric OC without ATS is unchanged and still open (INCODE<0, IHDDFL, ICBCFL); guards and limits in Gap §13. **O14-A (USG-T 2.8.1 and 2.7.0):** two more numeric ATS cases load as words: NPSTPS that differs only in steady-state records, and NPTIMES off in some records when the words, with NPTIMES on, act the same in those periods in any case (a check wider than needed, stated in Gap §13). Still refused: NPSTPS that changes between transient records and NPTIMES off where a TIMOT can be pending or act (both need a numeric writer). **Numeric OC with ATS records beyond flow (USG-T 2.8.1 and 2.7.0):** it also loads as words with transport (ISPCFL and the concentration columns of IOFLG), CLN, DPF, in fixed format `(5F10.3,4I10)` and with FASTFORWARD(C) and NPTIMES, run with both engines (`autotest/test_usgt_oc_numeric_write.py`). Fixed format loads only with ATS values that are exact in single precision (0.1 and 1.0E-5 are rejected); the other limits are in Gap §13. **Numeric OC with ATS records kept as lines (USG-T 2.8.1 and 2.7.0):** the files the word form cannot represent (a TIMOT cap or fixed-format value that is not a REAL, NPSTPS that changes between transient records, NPTIMES off where a TIMOT can be pending, ICBCFL before 2, FASTFORWARD(C) or ITRNSP 2 with a larger record NPTIMES, ITRNSP 2 or 4 without SAVE HEAD) now load as their lines (`ats_records`) and are written back as they are, run with both engines (`autotest/test_usgt_oc_numeric_records.py`); the files USG-T does not run as written are rejected with the line and its stress period, and the remaining FloPy limits are listed apart (Gap §13). |
| CHD | `CHD` | `MfUsgChd` | ✅ Full | `gwf2chd7u1.f` | Node-based unstructured. Internal nodes 0-based, file I/O 1-based. AUX transport concentrations. Programmatic authoring tested. float64 precision. **Verified** **Stage 5.LISTS-DISU:** on unstructured grids `load` reads what USG-T 2.8.1 reads with ULSTRDU and the parameter routines of `parutl7.f`: PARAMETER (with and without INSTANCES, names as URWORD reads them, the PVAL value when the model has one), SFAC (also inside a parameter definition), OPEN/CLOSE and EXTERNAL, and AUXILIARY as well as AUX. The rows are read with FloPy `ulstrd`; the lists are kept expanded and are written without those records. Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_lists_disu.py`: hand-written file = file loaded and rewritten by FloPy, plus sensitivity to SFAC). Limit: an OPEN/CLOSE name in quotes that holds a blank fails on load, although USG-T reads it. The status of this row predates these checks and is not re-certified here. |
| WEL | `WEL` | `MfUsgWel` | ✅ Full | `gwf2wel7u1.f` | Rates on GWF and CLN nodes, AUX transport concentrations, `ITMPCLN`, and programmatic authoring tested. CLN connectivity is handled by `MfUsgCln`. **Verified** |
| DRN | `DRN` | `MfUsgDrn` | ✅ Full | `gwf2drn7u1.f` | Node-based unstructured. Internal nodes 0-based, file I/O 1-based. AUX transport concentrations. Programmatic authoring tested. **Verified** **Stage 5.LISTS-DISU:** on unstructured grids `load` reads PARAMETER, SFAC, OPEN/CLOSE and EXTERNAL as USG-T 2.8.1 reads them, with the same checks and the same limit as CHD (`test_usgt_lists_disu.py`). AUXILIARY is read as well as AUX and the cell-by-cell file name is taken from the name file. The status of this row predates these checks and is not re-certified here. |
| RIV | `RIV` | `MfUsgRiv` | ✅ | `gwf2riv7u1.f` | Node-based, internal nodes 0-based, file I/O 1-based, AUX concentrations. G02 (USG-T 2.8.1 `GWF2RIV7U1AR`): the DISU header is `MXACTR IRIVCB [options]` with IRIVCB = `ipakcb` (it was written from `irdflag`, 50 by default, so the user's CBC unit was lost); load keeps IRIVCB and the CBC output entry. `irdflag` stays in the signature but is ignored (warns if it differs from `ipakcb`). No undeclared `irch` column: USG-T reads node, stage, cond, rbot and the declared AUX values in declaration order (ULSTRDU); trailing values are ignored on load with a warning, and an `irch` field that is not declared as AUX is rejected before writing. A variable declared as `AUX IRCH`/`AUXILIARY IRCH` (any case, whole-token match) is an ordinary AUX variable and is kept on load, write and reload; FloPy does not declare it automatically. Executable checks (DISU): CBC on the requested unit (55, 61) = hand-written file, Q = C(stage−h); IRIVCB 0 and −1 controls; hand-written `AUX IRCH` file = FloPy load+rewrite (heads, RIV flow, CBC AUX value). Not Full: DISU writer ignores fixed format (IFREFM=0); PARAMETER/SFAC/OPEN-CLOSE/EXTERNAL lists and BINARY input not supported (G15/F5k/F5i). **Stage 5.LISTS-DISU:** on unstructured grids `load` reads PARAMETER, SFAC, OPEN/CLOSE and EXTERNAL as USG-T 2.8.1 reads them, with the same checks and the same limit as CHD (`test_usgt_lists_disu.py`). The warning for values after the AUX values covers only the stress-period rows of the RIV file itself. The status of this row predates these checks and is not re-certified here. |
| GHB | `GHB` | `MfUsgGhb` | ✅ Full | `gwf2ghb7u1.f` | Node-based, internal nodes 0-based, file I/O 1-based, AUX transport concentrations. Programmatic authoring tested. **Verified** **Stage 5.LISTS-DISU:** on unstructured grids `load` reads PARAMETER, SFAC, OPEN/CLOSE and EXTERNAL as USG-T 2.8.1 reads them, with the same checks and the same limit as CHD (`test_usgt_lists_disu.py`). AUXILIARY is read as well as AUX and the cell-by-cell file name is taken from the name file. The status of this row predates these checks and is not re-certified here. |
| RCH | `RCH` | `MfUsgRch` | ⚠️ Partial | `gwf2rch8u1.f` | INRCHZONES crash bug fixed (2026-05-20). INCONC/INIRCH spacing fixed. G01 (partial; source USG-T 2.8.1, run with 2.8.1 and 2.7.0): the `selev`/`iznrch` arrays are kept and the RTS zone count is written as an integer (F39/F40); SEEPELEV and one-zone RTS models match hand-written controls. RCH-B2 (USG-T 2.8.1 and 2.7.0): INRCHZONES and INSELEV are kept per stress period (`iniznrch`, `inselev`; F42), arrays are read and written only with a value > 0, the period 1 INRCHZONES sets the zone count (a different RTS header count is kept, as USG-T does not use it), and IZNRCH without RTS, RTS without period 1 zones, a later change of the zone count and non-integer stress-period keys are rejected (F43); two-zone RTS models over several periods and SEEPELEV 1/0/-1 models match hand-written controls. Partial is a correction of the documented status, not a loss of function. **Stage 5.RCH-F41:** IRCHCONC is kept per component (`irchconc`, 0 or 1 for each of the MCOMPT components; a file with `1 0` was rewritten as `1 1` with one array more), only the concentration arrays of components with flag 1 are written, and INCONC is written only in periods with data. On unstructured grids with NRCHOP=2, without CONC and RTS, a period without `irch` reuses IRCH (INIRCH -1), period 1 must read it, and load keeps the INIRCH < 0 read (`inirch`, only values < 0 on DISU). Keywords are read as whole words in any case, as URWORD does. On structured grids with NRCHOP=2 the INIRCH of each period is kept on load (`inirch`); USG-T uses it as the number of recharge cells in the transport terms (`gwt2bndsu1.f` :3521) and in the RTS updates (`glo2basu1.f` :3353), so with CONC or RTS a new model writes NROW*NCOL, a lower value read from a file is kept with a warning, and `inirch_ncpl=True` writes NROW*NCOL. With CONC or RTS (both grids) a period without `irch` writes the current IRCH with its full count, a reuse read from a file or given (`inirch` < 0) is kept with a warning, and `inirch_ncpl=True` writes the current IRCH. Not written (`NotImplementedError`, with the equivalent input in the message): RTS with an IRCH cell that USG-T looks up outside the IZNRCH values it read. Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_rch_f41.py`). Open: `MfUsg.load` does not read the RTS file contents (`MfUsgRts` does, see RTS), fixed format. **Stage 5.REUSE:** `load` keeps the reuse of RECH read from a file: a period with INRECH < 0 has no RECH data and is written again as a reuse (before, RECH was written in every period, and with RTS USG-T applies the RTS record again when it reads RECH). On unstructured grids with NRCHOP=2 a period that reuses RECH with fewer IRCH nodes is written, and USG-T applies by position the volumetric rate of the nodes of the period in which RECH was read (`gwf2rch8u1.f` :390-397); with more IRCH nodes it is written when an earlier period read RECH for those positions (USG-T sets positions 1 to NIRCH on each read and keeps the others), and raises `ValueError` before the file is opened when no period read them (USG-T allocates RECH without initial values, :151; a protection, not support). Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_reuse.py`, `test_usgt_rch_f41.py`: FloPy file = hand-written file, plus sensitivity) for NRCHOP 1 to 3 with CONC and RTS on DISU and NRCHOP 2 on one-layer DIS; a loaded RTS file that reuses IRCH and RECH is reproduced on rewrite. Without an engine run: the reuse with NRCHOP 3 on structured grids (load and write only) and with NRCHOP 1 on structured grids (not tested). Not changed: upstream `ModflowRch.load` keeps the arrays as data of every period. Integer index arrays read with a 0 factor are loaded as the values in the file: see U-6 in `USGT_improvements.md`. |
| RTS | `RTS` | `MfUsgRts` | ⚠️ Partial | `glo2basu1.f` (SGWF2BAS8OPEN), `gwf2rch8u1.f` | Recharge time-series file read by RCH with the `RTS` option (IURTS = IUNIT(9)). G03: the name-file entry is kept as a reference to an opaque file; see Gap §10. `MfUsg.load` does not read the file contents. Since G01 (F39) RCH with the `RTS` option is written; a one-zone RTS model matches its control with USG-T 2.8.1 and 2.7.0, and since RCH-B2 (F42) two-zone RTS models over several periods with a fixed zone count match their controls (see RCH). O7-A (USG-T 2.8.1 and 2.7.0): `MfUsgRts` builds, writes and loads the file, one record per line (`tstart tend factor value(1..nzones)`, read as USG-T reads it with `READ(unit,*)`; nzones is INRCHZONES of stress period 1). `MfUsg.load` still keeps the entry opaque; a `MfUsgRts` in the model takes the place of the kept entry. **O9-A:** `MfUsg.load` loads the RTS entry as `MfUsgRts` when RCH was loaded with the `RTS` option and the entry is a relative path inside the workspace, with a name without blanks, commas or quotes, and without options; `write_input` then rewrites the file. Any other entry stays opaque. Stated in the docstring: USG-T reads the next record early when a time step is planned past `tend`, so a record that starts after the end of a stress period leaves a gap without series recharge. Not Full. |
| EVT | `EVT` | `MfUsgEvt` | ✅ | `gwf2evt8u1.f` | EVT Fullness Card B (Stage 4): from-scratch authoring + round-trip tested for `NEVTOP`=1/2/3 (structured + unstructured `NEVTOP=2` with `MXNDEVT`; `IEVT` 0-based internal / 1-based file, layer-range (structured) and node-range (unstructured) validated), transport `IETFACTOR` 0/<0/>0 with per-`MCOMP` `ETFACTOR` (scalar or array), and per-SP reuse (`-1`). Fixed a real round-trip bug (`load` dropped `IETFACTOR`) and made the writer emit 3 dataset-1 ints whenever transport is active. Plus a USG-T 2.7 executable smoke (`test_usgt_exe_evt_from_scratch`). **Stage 4.6F-A: `NPEVT` EVTR array parameters are now preserved (load → write → reload) and authored from scratch** — optional `PARAMETER NPEVT` line + `UPARARRRP` defs (PTYP='EVT', `INSTANCES`) + per-SP `UPARARRSUB2` activations; `parameters={name: {parval, clusters \| instances}}`/`evtr_parm`, auto `NPEVT`, first period must activate, validated before opening. `expand_parameters=True` keeps the legacy expanded `NPEVT=0` write. Reuses the shared ETS array-parameter helpers. **Stage 4.6F-B: ETS zonal time-series (`ETS MXZNEVT`/`INEVTZONES`) is deferred** — the Fortran audit shows it is an ATS-coupled dynamic execution mode (requires `IATS>0`, else `STOP`; an external `IUETS` time-series read progressively during the run that supersedes the EVTR array), not static I/O; it now fails explicitly **per branch** (authoring + load of `ETS MXZNEVT` and of a per-SP `INEVTZONES`), no partial parse, with the full Fortran spec in `USGT_STAGE4_16_EVT_ETS_ZONAL.md`. Kept `✅` not `Full` for that one honest gap. See `USGT_STAGE4_EVT_FULLNESS.md`. **Stage 5.NTCOMP-B2:** `IETFACTOR`/`ETFACTOR` are written and read when a BCT package is registered (USG-T reads them only with BCT in the name file, even with ITRNSP=0), with MCOMPT values (mobile components + temperature, no immobile components); a scalar is used for every component and a list needs exactly MCOMPT values; free-format records may span lines (null values and `/` are rejected, not supported) and fixed format uses 20F10.3 records. Stale counts (BCT removed, added without its constructor or with changed counts) raise `ValueError` before anything is written when the factor is active. Run with USG-T 2.8.1 and 2.7.0 with heat (hand-written control and temperature-factor sensitivity). **Verified** **Stage 5.REUSE:** `load` keeps the reuse read from a file: a period with INSURF, INEVTR, INEXDP or INIEVT < 0 has no data and is written again as a reuse (USG-T applies the EVT transport terms only when the array is read). `inievt` works as `inirch` in RCH: < 0 reuses IEVT (both grids), >= 0 is the structured count written (on DISU the count is the array size); load keeps the values read. With transport a new model writes IEVT again in the periods without data, and a reuse or a structured count below NROW*NCOL read from a file is kept with a warning (`gwt2bndsu1.f` :3177-3182); a structured count above NROW*NCOL with transport raises `ValueError`. Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_reuse.py`: FloPy file = hand-written file, plus sensitivity) for NEVTOP 1 to 3 on DISU and NEVTOP 2 on one-layer DIS. Load and write only, without an engine run: NEVTOP 1 and 3 on structured grids, a count below NROW*NCOL kept with the warning, and a count above NROW*NCOL without transport (written as read). Not changed: upstream `ModflowEvt.load` keeps the arrays as data of every period. Integer index arrays read with a 0 factor are loaded as the values in the file: see U-6 in `USGT_improvements.md`. The status of this row predates these checks and is not re-certified here. **O9-A (USG-T 2.8.1 and 2.7.0):** the `ETS` option is written and loaded, which closes the Stage 4.6F-B deferral: `ETS n` on the NEVTOP line (`mxetzones`), `INEVTZONES c` on the flags line of every stress period (`inznevt`) and the IZNEVT zone array after IEVT (`iznevt`), with the maximum ET rate taken from an EVS file (`MfUsgEvs`). Load finds the keywords as USG-T does (any case, after `#`, up to column 199 of the flags line); `ETS` without a number, or with 0, takes the count of stress period 1, or 1. Stress period 1 must read zones and later counts must keep its count (`ValueError`). Where the engines apply the series wrongly without a message, FloPy completes the file or refuses it: with NEVTOP 2 it writes the full INIEVT count and refuses a short or negative one; a later period that reads EVTR, or on DISU an IEVT with other nodes, writes the current zones again when `inznevt` has no value for it, and a value < 0 given or loaded there raises `ValueError` before the file is opened (load keeps it and warns); a DISU IEVT with another number of nodes without `iznevt` raises `ValueError`. IEVT layers above 1 (DIS) or nodes above NIEVT (DISU) with `ETS` raise `NotImplementedError` (a protection, not support: USG-T reads their zone outside the IZNEVT values it read). `check()` warns without an OC package with adaptive time stepping and for a zone above the count. Upper-case parameter instance names load. FloPy refuses more than needed in cases stated in the docstring (a zone < 0, a series record that starts exactly at the start of the period, a DISU IEVT with fewer nodes). Covered by `autotest/test_usgt_ets_evt_series.py`: hand-written files and FloPy files give the same ET with local USG-T 2.8.1 and 2.7.0 builds, with sensitivity controls. |
| EVS | `EVS` | `MfUsgEvs` | ⚠️ Partial | `glo2basu1.f` (SGWF2BAS8OPEN), `gwf2evt8u1.f` | ET time-series file read by EVT with the `ETS` option (IUETS = IUNIT(6)). G03: the name-file entry is kept by `MfUsg.load`/`write_input` as a reference to an opaque file (contents not read by `MfUsg.load`); see Gap §10. EVT with `ETS` still fails to load (`NotImplementedError`), so a model using EVS is rewritten only with EVT skipped by `load_only`. O7-A (USG-T 2.8.1 and 2.7.0): `MfUsgEvs` builds, writes and loads the file as `MfUsgRts` does (nzones is INEVTZONES of stress period 1; the series replaces EVTR). `MfUsg.load` still keeps the entry opaque, and since `MfUsgEvt` has no `ETS` option EVS runs only with a hand-written EVT. **O9-A:** `MfUsgEvt` has the `ETS` option, so EVS runs with an EVT written by FloPy, and `MfUsg.load` loads the EVS entry as `MfUsgEvs` when EVT was loaded with `ETS` and the entry is a relative path inside the workspace, with a name without blanks, commas or quotes, and without options (any other entry stays opaque). The number of zones comes from the model EVT and `check()` compares it. Stated in the docstring: USG-T reads the next record early when a time step is planned past `tend`, so a record that starts after the end of a stress period leaves a gap without series ET, also in nodes without a zone. Not Full. |
| ETS | `ETS` | `MfUsgEts` | ⚠️ Partial | `gwf2ets8u1.f` | Authoring tested for NETSEG=1, NETSEG>1 (PXDP/PETM), NETSOP=2 (IEVT), and IESFACTOR transport flag. **Stage 4.4A: ETSR array parameters are now preserved** (load → write → reload keeps `NPETS>0` in item 2a, the definition blocks, and per-period activation records, incl. `INSTANCES`; ETSS/ETSX/IETS/PXDP/PETM stay plain arrays — the mix the Fortran allows). USG-T reads `NPETS` from item 2a (`UPARARRAL` called with `IN=-1`), so no `PARAMETER` line is written. Opt-in expanded fallback (`expand_parameters=True`) still writes `NPETS=0`. **Stage 4.6C-D: from-scratch ETSR array-parameter authoring is now supported** — pass `parameters={name: {parval, clusters | instances}}` + `evtr_parm={kper: [(name, instance_or_None), ...]}` (ergonomic dict built into a `ModflowParBc` via `build_array_parameter_bc_parms`; `NPETS`/`nclu` auto; partyp defaults/validated `ets`; first period must activate); normalize + validate before opening (`ValueError`, no partial file). Shared write helper `flopy/mfusg/_usgt_parameters.py` reuses `ModflowParBc` (no second parser). Still not `Full` (only ETSR parameterized; parametric execution not USG-T smoke-tested). See `USGT_STAGE4_04_PARAMETERS_ETS.md` / `USGT_STAGE4_14_ETS_PARAMETER_AUTHORING.md`. **Stage 5.NTCOMP-B2:** `IESFACTOR`/`ESFACTOR` follow the same rules as EVT (BCT in the model, MCOMPT values, records of 20 in fixed format); any IESFACTOR other than 0 reads ESFACTOR (as USG-T), so `esfactor=None` with IESFACTOR≠0 and transport raises `ValueError` instead of writing ones; without BCT item 2a has four integers; in fixed format an ESFACTOR that does not fit 10 columns as 10.3e raises `ValueError` before the file is opened. Run with USG-T 2.8.1 and 2.7.0 with heat (ESFRACTION echo, hand-written control, sensitivity). **Verified** **Stage 5.REUSE:** `load` keeps the reuse read from a file (a flag < 0 for the surface, rate, extinction depth, IETS or segment arrays; INIETS and INSGDF among them), with `iniets` as `inievt` in EVT and the same rules with transport (`gwt2bndsu1.f` :3220-3225). On DISU a period that reuses IETS keeps its NIETS shape (`gwf2ets8u1.f` :250). Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_reuse.py`) for NETSOP 1 to 3 on DISU and NETSOP 1 on one-layer DIS. Load and write only, without an engine run: NETSOP 3 on structured grids, the reuse of PXDP and PETM (INSGDF < 0), the counts below and above NROW*NCOL, and NETSOP 2 on structured grids, where the local USG-T 2.8.1 and 2.7.0 builds stop at the IETS layer check (:357 uses an NLAY that :192-193 does not take from the grid; not seen with the official executables). Integer index arrays read with a 0 factor are loaded as the values in the file: see U-6 in `USGT_improvements.md`. **O9-A (USG-T 2.8.1 and 2.7.0):** with NETSEG > 1, INSGDF >= 0 is written when any PXDP or PETM array has data in a stress period, with the current array for the ones without data (before, a PETM given alone was dropped or a period was written short). Upper-case parameter instance names load. Segmented models, also with PXDP or PETM read again in later periods, and models with an ETSR parameter (NPETS > 0) match hand-written controls with local USG-T 2.8.1 and 2.7.0 builds (`autotest/test_usgt_ets_evt_series.py`). NETSOP 2 on structured grids stays open (the local builds stop, as said above). |
| HFB | `HFB6` | `MfUsgHfb` | ⚠️ Partial | `gwf2hfb7u1.f` | Node-based. Non-parametric static, structured static, and `TRANSIENT_HFB` IHFBRD = >0/0/-1 semantics implemented and tested. **Stage 4.4B: HFB list parameters (`NPHFB>0`) are now preserved** (load → write → reload keeps the definition blocks with `NLST` barrier rows, `NACTHFB`, and the active names; barriers 0-based internal / 1-based file; parameter-defined and non-parametric barriers can mix). Uses the shared list-parameter helpers in `flopy/mfusg/_usgt_parameters.py` (`UPARLSTRP`/`UPARLSTSUB`). Barrier lists (parameter `NLST` rows and non-parametric `NHFBNP` rows) also support leading `SFAC`/`OPEN/CLOSE`/`EXTERNAL` list controls via the shared `_usgt_list.begin_list_block` (list-control follow-up; `SFAC` scales `HYDCHR`, `EXTERNAL` via `ext_unit_dict` else `NotImplementedError`). **Stage 4.6C-A: from-scratch `NPHFB>0` parameter authoring is now supported** — pass `parameters={name: {parval, data, ...}}` + `acthfb_names` (ergonomic input: `data` array-like, `nphfb`/`mxfb`/`nlst`/`nacthfb` auto; partyp defaults/validated `HFB`; structured + unstructured); normalize + validate before opening (`ValueError`, no partial file). Still `⚠️ Partial` / not `Full`: `TRANSIENT_HFB`+`NPHFB>0` and parameter `INSTANCES` raise `NotImplementedError` (the last matches the Fortran). See `USGT_STAGE4_04_PARAMETERS_HFB.md` / `USGT_STAGE4_11_HFB_PARAMETER_AUTHORING.md`. **Verified** |
| GNC | `GNC` | `MfUsgGnc` | ✅ | `disu2gncn1.f` | **Verified** |
| LAK | `LAK` | `MfUsgLak` | ✅ | `gwf2lak7u1.f` | LAK Fullness Card D (Stage 4): from-scratch authoring + round-trip tested for no-transport, classic transport (`CPPT`/`CRNF`), `TRANSPORTBOUNDARY` (one `CLAKE(1:NSOL)` line per lake, MCOMP>1), and `TABLEINPUT` (per-lake tab unit + external registration). Fixed six authoring bugs (conc_data mis-assignment; `flux_data=None` crash; conc_data accessed without transport; TRANSPORTBOUNDARY 9b written per-component instead of one-line-per-lake; load stored conc as strings; `transportboundary` flag not synced to the header keyword) and added validation (flux_data required; TRANSPORTBOUNDARY needs transport; clake nlakes×mcomp; transport needs conc_data). A review follow-up further validates authoring inputs in `__init__` so malformed input fails with a clear `ValueError` instead of crashing in `write_file()`: TABLEINPUT requires exactly one `tab_file`/`tab_unit` per lake; `conc_data` is checked per written period (every `(lake, component)` present; classic 2 values for `WTHDRW>=0` / 3 for `WTHDRW<0`; TRANSPORTBOUNDARY a single value); `flux_data` requires one dataset-9a entry per lake. `Ex8_Lake` real-model round-trip/run kept. **Stage 4.6D: multi-lake + sill/connectivity (datasets 7/8) are now authored from scratch and validated** — `sill_data={kper: [([IC, lake1..lakeIC], [sill1..sill_{IC-1}]), ...]}` (lake numbers 1-based, center first; `IC>=2`); `_validate_sill_data` checks `kper` range, `ITMP>0` (the Fortran only reads ds 7/8 when `LKARR`/`BDLKNC` are (re)specified), IC/list/sillvt consistency, and lake-id range/uniqueness before opening the file. Two from-scratch round-trip tests (no-transport and classic `mcomp=1`) + 7 negatives. Kept `✅` not `Full` — remaining gaps: `TABLEINPUT` bathymetry table **contents** are external; GAGE coupling separate; multi-lake-with-sill from-scratch *execution* is not exe-smoke-tested (manual tier; `Ex8_Lake` covers LAK execution). See `USGT_STAGE4_LAK_FULLNESS.md` / `USGT_STAGE4_15_LAK_MULTILAKE_CONNECTIVITY.md`. **O12-B (USG-T 2.8.1 and 2.7.0):** NSSITR/SSCNCR are written and loaded when THETA < 0 or ITRSS <= 0 (`gwf2lak7u1.f` :123-165; every period TRTOSS gives ITRSS = -1 in 2.8.1, and 2.7.0 then reads THETA only: FloPy warns); a fixed-format THETA < 0 record without SURFDEPTH loads as 0. TRANSPORTBOUNDARY writes one CLAKE value per lake (NSOL = 1): MCOMP + IHEAT > 1 raises `NotImplementedError` (ENG-LAK-2: the local builds end normally but the other components and the temperature get no mass from the lake), which corrects the "MCOMP>1" stated earlier in this row. TRANSPORTBOUNDARY without BCT is kept with a warning (USG-T ignores it). With BCT the engine behaviour is undefined (ENG-LAK-1, an assignment to a pointer that is not associated, `gwt2bndsu1.f` :4153): the macOS arm64 executables (the MODFLOW-ORG/mfusgt v2.8.1 release and local builds of 2.8.1 and 2.7.0) stop in GWT2LAK1BD; the Windows and Linux x86_64 executables of that 2.8.1 release end normally, with results not verified; other builds were not measured. FloPy warns and still writes the file; data set 3 loads with or without CLAKE, and with TABLEINPUT it is written as `STAGES [SSMN SSMX] LAKTAB`, the form USG-T reads. TABLEINPUT with transport in the lake raises `NotImplementedError` (ENG-LAK-3: the engine does not read LAKTAB and stops). The checks run on construction, on load and again before the file is opened. Run with local builds of USG-T 2.8.1 and 2.7.0 (`autotest/test_usgt_lak_transport.py`): classic transport with MCOMP = 1, TABLEINPUT without transport and the NSSITR rule. Not handled: LAK on DISU, THETA < 0 in free format without SURFDEPTH, IMCOMP > 0 and THETA < 0 without an engine test. |
| CLN | `CLN` | `MfUsgCln` | ✅ Full | `cln2basu1.f`, `cln2props1.f` | From-scratch authoring + round-trip tested for `PROCESSCCF`/`ICLNGWCB`, the 9-field `ISHAPE` node records, and `GENERAL_SEC` tabular shapes; also exercised by the Ex3 CLN conduit real models. Promoted to Full (Stage 3 Card 8). **Verified** **Stage 5.CLN-T1:** the CLN transport data follow `SGWT2BCT1CLN` of USG-T 2.8.1: the per-component block is written for the NTCOMP components (species, temperature with IHEAT=1, immobile components), SPATIALREACT gives MCOMP SPTLRCT arrays per component, and ZODRW/FODRW are written only for IZOD/IFOD 1 or 3 and only for the species. `write_file` rejects, before the file is opened, a BCT package or model counts that no longer give the arrays the package was built with. Guards (`NotImplementedError`, a protection, not support): SPATIALREACT without CHAINDECAY, and IZOD/IFOD=3 with IADSORB=0 (USG-T reads arrays it did not allocate). Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_cln_transport.py`: heat, immobile components, decay and SPTLRCT; FloPy file = hand-written file, plus sensitivity). Open: BAS DPIN (USG-T does not use the CLN CONC it reads), ICLNNDS>0, rectangular/BHE conduits and NCLN=0. **Stage 5.CLN-T2:** with OPTIONS TRANSIENT, `MfUsgCln` keeps, writes and loads the per-period records that `CLN1RP` of USG-T 2.8.1 reads after the CLN transport data (`cln2basu1.f` :742-978): NIB0 NIB1 NIBM1, the U1DINT list of nodes made inactive and one line per node made active or prescribed head, with `HEAD h`, `AVHEAD` or no keyword. New keyword argument `transient_ibound={kper: {"ib0": [node], "ib1": [(node, head)], "ibm1": [(node, head)]}}` (CLN nodes numbered from 1; `head` a number, `"AVHEAD"` or None), required with `transient=True` (`{}` for no change; periods not given are written `0 0 0`). Free and fixed format. `write_file` raises `ValueError` before the file is opened for records without the option, the option without records, periods outside the model, node numbers outside 1 to NCLNNDS and, when the model has no TIB package, a node made active or prescribed while inactive without HEAD or AVHEAD (USG-T stops). Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_cln_transient.py`: FloPy file = hand-written file in free and fixed format, plus sensitivity). Change from upstream: a CLN file with OPTIONS TRANSIENT and no records, which USG-T does not run, now raises `ValueError` on load; before, the option was kept and nothing was read or written. Open: AVHEAD on a node with no active neighbour is not checked (USG-T stops); the HEAD or AVHEAD value of a node made active is read but its effect was not seen in the engine runs; a node list read from EXTERNAL or OPEN/CLOSE is written inline; a fixed U1DINT control record with a negative LOCAT (USG-T reads a constant; FloPy load fails in `Util2d.load`) and a HEAD value with an exponent without a letter, such as `1.0+1` (USG-T reads it; FloPy load raises `ValueError`), are not read as USG-T reads them. The CLN IBOUND read with a 0 factor in OPEN/CLOSE, EXTERNAL and fixed form is run with the engine (`test_usgt_exe_cln_ibound_factor0_forms`); see U-6 in `USGT_improvements.md`. The status of this row predates these checks and is not re-certified here. |
| DDF | `DDF` | `MfUsgDdf` | ⚠️ Partial | `density.f` | Partial — FREE-format header and NONLINEAR table; HSEA/ISWIUN and interface output (`.zta`) supported without CLN, with scoped tests using local USG-T 2.8.1 and 2.7 builds (FloPy-written files give the same heads and interface elevations as hand-written files; HSEA sensitivity; interface elevation equal to the analytical value). Sharp-interface CLN and fixed-format DDF are explicitly unsupported (`NotImplementedError`). Structured sharp-interface execution remains unverified; structured non-sharp head output has a reproduced engine limitation (segmentation fault with saved heads). Stage 5.DDF-B1: header and table written without rounding (USG-T reads the header in single precision; zero denominators and range checked on the single-precision values), input and the interface output registration validated before writing (tested cases); the reader accepts a documented subset of list-directed input; a missing HSEA/ISWIUN record stops USG-T at end of file in the DDF unit. Partial (was Full) because of the open items. See scoped validation and limitations in `USGT_improvements.md` (Stage 5.DDF-B1). **O13-B (USG-T 2.8.1 and 2.7.0):** ISHARP != 0 without CLN, written and loaded as `SHARPINT1AR` reads it (HSEA ISWIUN after the table, `density.f` :744-753), is now also tested for values other than 1: every ISHARP != 0 selects the sharp interface (:102), and ISHARP -1 and 99 gave the same heads and interface as ISHARP 1 on DISU with both builds. A structured grid of one layer ran with 2.8.1 and 2.7.0 (FloPy file = hand-written file, HSEA sensitivity) and one of two layers with 2.8.1 (2.7.0 not measured); this corrects the "structured sharp-interface execution remains unverified" stated earlier in this row. ISHARP != 0 (any value) with any CLN package still raises `NotImplementedError` on write and on load, before the density table is read (a protection, not support; the behaviour of the code does not change, the guard message and the docstring now state why): USG-T reads ZETASWI for the CLN nodes and does not use it; in ZETANODE (`density.f` :842-893) ICLN is never assigned (:872, :875, :876, :881) and a horizontal CLN node sets the whole global TOP array (:878); an angled CLN node whose depth FLENG*SIN(FANGLE) is less than its diameter is made horizontal (`cln2basu1.f` :454-458). Measured with the gfortran executables of 2.8.1 and 2.7.0 on macOS: a horizontal CLN node, also one the engine made horizontal, clipped the interface of the groundwater cells and changed their heads; with two CLN nodes, a truly angled isolated node changed the heads slightly, only with convertible CLN and only as the last node (cause not isolated); with one active vertical CLN node the interface of the grid was consistent, but the saturated fraction of the CLN with DDF was equal to that without DDF; in one model an inactive CLN node stopped the run with SIGILL (cause not isolated). Tests: `test_usgt_ddf_isharp.py` (guard with hand-written files that hold the ZETASWI record, for ISHARP 1, -7, -1, 2 and 99). Not handled: the Windows and Linux executables, the interface output with BAS DPOUT and with the OC head format (CHEDFM). |
| BCT | `BCT` | `MfUsgBct` | ⚠️ Partial | `glo2btnu1.f` | IDISP=1 and IDISP=2 (DLX/DLY/DLZ/DTXY/DTYZ/DTXZ), all 19 item 1a fields (ICT only 0 on write: `write_file` raises `NotImplementedError` for ICT = 1, which USG-T 2.8.1 and 2.7.0 stop on, and `ValueError` for values other than 0 and 1; a **behaviour change**, also against the official FloPy, whose `MfUsgBct` writes `ict` without a check; see the DPT section), A-W_ADSORB, ICHAIN, ISPRCT, ISOLUBILITY, IMULTI, IMASSWR options. From-scratch authoring tests (1-species, IDISP=2, multi-species) added 2026-05-30. Stage 5.NTCOMP-B1: `imconc` has IMCOMP components (was MCOMP) and the model exposes `imcomp` and the read-only `mcompt`/`ntcomp`; IMCOMP>0 is supported only without per-species options and in free format; with CHAINDECAY, A-W_ADSORB, IADSORB, IZOD or IFOD (per-species data that USG-T 2.8.1 also reads for immobile components) or in fixed format it raises `NotImplementedError`, which is a protection, not support. `write_file` rejects counts changed after construction (`ValueError`, before anything is written); removing BCT does not reset the model counts. Partial (was Full) because of the open items. **Stage 5.BCT-B1:** `load` reads the MBE unit numbers with any IFMBC≠0 (was IFMBC=1 only). The decay arrays follow the USG-T readers for IZOD/IFOD 1–4: ZODRS/FODRS (2) and ZODRW+ZODRS / FODRW+FODRS (3) only with IADSORB>0, and ZODRW+ZODRS+ZODRAW / FODRW+FODRS+FODRAW (4) only with A-W_ADSORB, also without adsorption; arrays the engine does not read are no longer required, kept or written. SOLUBILITY writes and loads SOLLIM and SOLSLOPE once, before the per-species arrays. `NotImplementedError` (protection, not support) for VARIABLE_SOLUBILITY (load and construction) and for IHEAT=1 with IADSORB=0 on a structured grid (load and write: the structured reader does not read BULKD but uses it). `write_file` rejects, before the file is opened, decay or solubility flags changed after construction without their arrays. Run with local USG-T 2.8.1 and 2.7.0 builds (SOLUBILITY and IZOD=4 with and without A-W_ADSORB: FloPy file = hand-written file, plus sensitivity). Still open: per-species data of immobile components (target 2.8.1), structured grids with IHEAT=1 and IADSORB=0 (guarded), VARIABLE_SOLUBILITY (guarded), IZOD/IFOD=3 without IADSORB (the engine uses an unallocated array), MBE unit numbers on a direct load without `ext_unit_dict`, CHAINDECAY/SPATIALREACT records, and the NTCOMP/MCOMPT consumers CLN and DPT (MDT: Stage 5.NTCOMP-B3; ETS/EVT: Stage 5.NTCOMP-B2). **Verified** **Stage 5.BCT-B2:** CHAINDECAY is written and loaded as `SGWT2BCT1S`/`SGWT2BCT1G` read it: NPARENT per species (`nparent`, required), then NPARENT values of JPARENT and STOTIO; with SPATIALREACT, one SPTLRCT array per layer for each parent instead of STOTIO. The data are checked when the package is built and again before writing. Run with local USG-T 2.8.1 and 2.7.0 builds on unstructured grids (`test_usgt_bct_b2.py`: FloPy file = hand-written file, sensitivity to STOTIO and SPTLRCT). On structured grids the records are read and written only: USG-T 2.8.1 reads JPARENT into an array it has already deallocated (`glo2btnu1.f` :912-923, :1165) and the gfortran builds stop there, so `write_file` warns. MULTIFILE is covered by a reading/writing test and an engine test (the root name is read in upper case). REACTION1 raises `NotImplementedError` (a protection, not support). **Stage 5.BCT-B3:** with immobile components (IMCOMP > 0) the per-species data (CHAINDECAY, ADSORB, FLICH and the decay arrays) are written and loaded for the immobile components too, in the order of the species loop of USG-T 2.8.1 (`glo2btnu1.f` :1146, :1732): mobile species, temperature, immobile components. The per-species lists then have mcomp + imcomp entries and JPARENT holds USG-T component numbers 1 to NTCOMP; with IMCOMP = 0 nothing changes. These data are USG-T 2.8.1 input: USG-T 2.7.0 reads only the concentration of an immobile component and reads such a file out of order without an error, so `write_file` warns. A-W_ADSORB follows `gwt2aw_adsorb.f`: ALANG_AW and BLANG_AW depend on IKAWI_FN (not on IAREA_FN), X2, X1 and X0 with IAREA_FN=4, SIGMA_RT with IKAWI_FN=3, and NAZONES, NATABROWS, the zone map and the area and K_AW tables with IAREA_FN=5 or IKAWI_FN=4; IAREA_FN=3, which stops USG-T, and values out of range raise `ValueError` before the file is opened. Guards (`NotImplementedError`, a protection, not support), each backed by a run: A-W_ADSORB with IMCOMP > 0, and CHAINDECAY with SPATIALREACT, a CLN package and a component with more parents than MCOMP. Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_bct_b3.py`: FloPy file = hand-written file, plus sensitivity; the immobile per-species cases with 2.8.1 only). ANGLEX has NJAGS values with DISU `IDSYMRD=1` (O8-A). **O12-A (USG-T 2.8.1 and 2.7.0):** VARIABLE_SOLUBILITY is written and loaded as `SGWT2BCT1S`/`SGWT2BCT1G` read it: `variable_solubility=True` or `solubility=2` with `sollimvar` and `solslopevar`, one per-layer value per mobile species, after ADSORB and FLICH (`glo2btnu1.f` :1236-1258, :1816-1837); on load the last of SOLUBILITY and VARIABLE_SOLUBILITY wins (:90-98). USG-T 2.7.0 reads it as 2.8.1 does. Guards (`NotImplementedError`, a protection, not support), each backed by a run with both builds: VARIABLE_SOLUBILITY with IMCOMP > 0 (the immobile arrays are stored out of bounds and change the mobile results), with IHEAT=1 (the mass budget reads SOLLIMVAR for the temperature outside the array, :2649, probe vs19), with a CLN package (CLN nodes never filled) and with a DPT package (segmentation fault). REACTION1 is written and loaded as `GWT2RXN1AR` reads it (`gwt2rxnu1.f` :42-168), after the item 1 records and the A-W zone data and before ICBUND: `reaction1=True`, `reactions` (list of dicts with `k`, `reactants`, `products`; USG-T component numbers), `amwcomp` (NTCOMP values) and `irxncb` (a positive unit is added to the name file as DATA(BINARY)). Data the engine stops on raise `ValueError` on construction, load and write. NRXN >= 2 with two or more participants on a side raises `NotImplementedError` (construction, load and write): engine defect ENG-RXN-1, `U1DINT(IPARTL(IR,1),…)` fills IPARTL(NRXN,NRXPART) by columns (:90-100) and the check at :107-140 stops the run (probes rx60-rx63); two reactions with one participant per side run (rx64, engine test). The effective first-order rate of a mobile species in a groundwater node is k / (PRSITY·Sn) (FVOL, :223-235); FVOL is 1 in CLN nodes and in the immobile domain. Item 1 is read word by word while the word before ends at column 197 or earlier (`glo2btnu1.f` :141 and URWORD; probes rx80-rx83, vs70, both builds): FloPy writes VARIABLE_SOLUBILITY and REACTION1 first and, when one of them is present, raises `ValueError` before opening the file if a word would not be read (in fixed format only one option word fits after the 19 fields). On load, the words of item 1 and of IRXNCB NRXN end at a blank, a comma or a tab, as URWORD reads them (probes vs71, rx73-rx75), and VARIABLE_SOLUBILITY or REACTION1 after the column limit is left out with a `UserWarning`, as the engine leaves it out, in free and fixed format (probes n1_vs_free_end198, n1f_vs_fixed_end198, n1_rx_noblock_*_end198, both builds), and a SOLUBILITY after the limit never overrides a VARIABLE_SOLUBILITY read before it (`UserWarning`; probes n2_vs_in_sol_out_*); a blank line before an array control record of the block raises `ValueError` (the engine stops, rx77/rx78). USG-T 2.7.0 does not read REACTION1 and stops: `write_file` warns; the level is "2.8.1 only". Run with local builds (`test_usgt_bct_solub_react.py`): FloPy file = hand-written file, sensitivity to the limit in one zone, uniform VARIABLE_SOLUBILITY = SOLUBILITY, A→B against a replica of the engine integrator (rtol 1e-5) with the MASS REACTION budget, two reactions A→B→C, IRXNCB output and DPT (IM MASS REACTION). Still open: fixed format in general (the other option words of item 1 after column 197 are lost without an error when neither VARIABLE_SOLUBILITY nor REACTION1 is present, and on load FloPy still takes them from the whole line, SOLUBILITY included when no VARIABLE_SOLUBILITY was read: the engine runs without it, FloPy loads ISOLUBILITY=1 (probes n2_sol_out_alone_*, n2_vs_out_sol_out_*); base item), NRXN >= 2 with several participants per side (engine defect ENG-RXN-1), REACTION1 with CLN, heat or an immobile product without an engine test (probes rx33-rx35 ran), a comment line inside the reaction block (the engine stops; FloPy never writes one), quoted words in item 1, attributes other than `reaction1` and `solubility` changed after the build (for example `irxncb`: the name file keeps the unit of the build). |
| PCB | `PCB` | `MfUsgPcb` | ✅ Full | `gwt2bndsu1.f` | Prescribed Concentration Boundary. Node-based `(node, iSpec, conc)`; 0-based internal / 1-based file. Field order verified vs Fortran; from-scratch authoring + round-trip tested (Stage 3 Card 8); exercised via the Ex transport models. **Verified** |
| MDT | `MDT` | `MfUsgMdt` | ✅ | `gwt2mdtu1.for` | Matrix Diffusion Transport. MDT Fullness Card C (Stage 4): field order Fortran-audited and from-scratch authoring + round-trip tested for the header options (`FRAHK`/`FRADARCY`/`TSHIFTMD`/`SEPARATE_AI2`/`MULTIFILE_MD`, only when `IDPF==0`), base arrays (`MDFLAG`/`VOLFRACMD`/`PORMD`/`RHOBMD`/`DIFFLENMD`/`TORTMD`; `VOLFRACMD` skipped when `IDPF!=0`), per-species `KDMD`/`DECAYMD`/`YIELDMD`/`DIFFMD`, and `AIOLD1MD`/`AIOLD2MD` under `TSHIFTMD > 1e-10` (the Fortran threshold, applied consistently; TSHIFTMD written in general format so small valid values are not rounded to 0). Fixed real bugs (`load` dropped `FRAHK`/`FRADARCY` via a case mismatch; `write_file(f=handle)` crashed; stray debug print) and added validation (FRAHK⊕FRADARCY, IDPF-options, MULTIFILE needs `imdtcf>0`, per-`MCOMP` list lengths). Still **round-trip-run via the three Ex7 real models**. **Stage 4.7B: MDT execution is covered by those Ex7 models**; the remaining gaps are **manual tier** — chained-decay `NTCOMP>MCOMP` (the array reads loop over `NTCOMP`, but exercising it needs a tailored BCT chained-decay setup) and the `SEPARATE_AI2`/`MULTIFILE_MD` per-component binary AI-output files. Kept `✅` not `Full`. See `USGT_STAGE4_MDT_FULLNESS.md` / `USGT_STAGE4_18_EXE_VERIFICATION.md`. **Stage 5.NTCOMP-B3:** the per-species arrays (`KDMD`/`DECAYMD`/`YIELDMD`/`DIFFMD`, and `AIOLD1MD`/`AIOLD2MD` with `TSHIFTMD`) are built, written and loaded for the MCOMP species plus the temperature when IHEAT is 1 (USG-T reads them for `ICOMP = 1..NTCOMP`, `gwt2mdtu1.for:251`); it used `model.mcomp` and wrote one block less with heat, without an error. IMCOMP>0 raises `NotImplementedError` (USG-T reads NTCOMP blocks into arrays sized for MCOMPT, `gwt2mdtu1.for:169`), which is a protection, not support. A removed or unsynchronized BCT, and counts changed after construction, raise `ValueError` before the file is opened. `load` does not close a caller's handle. Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_mdt.py`, DISU, IHEAT=1). **Stage 5.MDT-FIXED:** in a fixed-format model USG-T reads IMDTCB and IMDTCF with `FORMAT(I10)` from two records and skips no comment (`gwt2mdtu1.for` :76-85); `write_file` and `load` now use those two records (the heading and one-line header written before stopped USG-T 2.8.1 and 2.7.0 compiled with gfortran). The header options are read only in free format, so in fixed format they raise `ValueError`. `MfUsg.load` must read BAS6 before MDT. Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_mdt_fixed.py`); with IDPF!=0 the fixed format is checked by reading and writing only. |
| DPF | `DPF` | `MfUsgDpf` | ✅ | `gwf2dpf1u1.f` | Stage 5.01 (checked against USG-T 2.8.1 `GWF2DPFU1AR`, lines 111–191, identical in 2.7.0): `PHIF`…`BPIM` are written and loaded layer by layer (`DO 200`), after the complete `IUZONTABIM`, `IBOUNDIM` and `HNEWIM` blocks. Earlier multi-layer files were written property by property, which USG-T mis-reads (and FloPy itself mis-read for ≥2 Richards layers); they are not auto-detected and must be regenerated from the original data. Conditional reads follow the effective LAYCON (LPF `LAYTYP` mapping incl. `THICKSTRT`; BAS `RICHARDS`/`RICHARDS_HP` turn every LAYCON≠0 into 5); `TABRICH`/`BUBBLEPT` are taken from BCF or LPF; the default unit is passed to the package so `write_input()` works. Tests: layer order, manual Fortran-order load, two Richards layers ±`BUBBLEPT`, mixed layers ±`TABRICH`, DISU `nodelay=[3,2]`, `OPEN/CLOSE` + shared `EXTERNAL`, name-file unit; executable check (confined two-layer model): FloPy-written DPF = hand-written Fortran-order DPF (atol 1e-6). Not Full: Richards (LAYCON=5) DPF has comparative executable evidence only (FloPy-written and hand-written DPF gave identical heads with an all-LAYCON-5 LPF model, with and without `BUBBLEPT`). The 9–13 % flow-budget discrepancy of those runs was traced, for that small case with USG-T 2.8.1, to the immobile storage of the CHD cells, which the CONSTANT HEAD term does not include (see Gap §5). D7 stage 1 (USG-T 2.8.1 `U1DREL8`): with BAS `DPIN`/`DPIO` `HNEWIM` is float64 (17-digit text, REAL `CNSTNT`/`CONSTANT`, binary loaded only through a negative unit with the 52-byte header and no multiplier). D7 stage 2: binary `HNEWIM` output through `EXTERNAL -n` and a `DATA(BINARY)` file of the package (REAL*8 with `DPIN`/`DPIO`, REAL otherwise), without replacing files or name-file entries of other components (see Gap §5). **Verified** |
| DPT | `DPT` | `MfUsgDpt` | ⚠️ Partial | `gwt2dptu1.f` | DLIM condition checks both IDPF and IDISPIM. **Stage 4.6E: immobile-domain air-water adsorption (`A-W_ADSORBIM`) is now authored/loaded/written** for the array-only function-index branches — `IAREA_FNIM ∈ {1 (AMAX), 4 (X2/X1/X0)}` × `IKAWI_FNIM ∈ {1, 2}` (Langmuir A/B per species). Reads the option-line indices, RP1 area arrays (after heat), and RP2 ALANG/BLANG per species (before ADSORBIM), matching `dpt2aw_adsorb.f`. The scalar/tabular branches `IAREA_FNIM ∈ {2,3,5}` and `IKAWI_FNIM ∈ {3,4}` (zone map + `ROG_SIGMA`/`SIGMA_RT` + tables) raise a specific `NotImplementedError` (authoring + load, before any array read). See `USGT_STAGE4_06_DPT_AW_ADSORBIM.md`. Stage 5.DPT-B1: no PHIF/single-domain options with DPF (DPF registered when writing, `model.idpf` when loading), CONCIM for MCOMP+IMCOMP components (immobile only without reactions), options loaded in upper case with the last IMSAT word winning, default unit 158, file objects not closed; counts, DPF, the unsupported options, the current BCT package and the arrays needed by the current flags checked again by `write_file` before the file is opened. **Verified** **Stage 5.DPT-B2:** the SD_MASS_TR option (no DDTTR; DDTTRSD for each mobile species after the decay arrays and before CONCIM, `gwt2dptu1.f` :137-158, :301-308, :590-600) and, with BCT CHAINDECAY and SPATIALREACT, one SPTLRCTIM array per parent at the start of each component (:369-385) are written and loaded. The per-species data of the immobile components (ADSORBIM, FLICHIM, ZODRWIM, ZODRSIM, FODRWIM, FODRSIM) are written and loaded in the same species loop as the mobile species (:364-634); the per-species lists have mcomp + imcomp entries, as in BCT. SD_MASS_TR and everything of the immobile components are USG-T 2.8.1 input: 2.7.0 does not read them in this order, so `write_file` warns. Run with local USG-T builds (`test_usgt_dpt_b2.py`: FloPy file = hand-written file, plus sensitivity): SD_MASS_TR with mobile species (2.8.1); SPTLRCTIM of a mobile parent and daughter with one parent (2.8.1 and 2.7.0), of an immobile parent and of an immobile daughter (2.8.1); immobile IADSORBIM, IZODIM and IFODIM 1, 2 and 3 (2.8.1; sensitivity only for the value 1 of each). Load and write only, without an engine run: SD_MASS_TR with DPF flow, with immobile components, with reactions or with SPTLRCTIM, and SPTLRCTIM with two parents. Guards (`NotImplementedError`, a protection, not support): IHEAT=1, IZODIM/IFODIM 3 without adsorption, A-W_ADSORBIM with immobile components. Not supported: IZODIM/IFODIM 4. INPUTSAT is written with a warning: the local builds stop when they read it. **O13-A (USG-T 2.8.1 and 2.7.0):** IZODIM/IFODIM=4 with A-W_ADSORBIM is written and loaded as `gwt2dptu1.f` reads it (:473-504, :554-585): for each component ZODRWIM, ZODRSIM and ZODRAWIM (FODRWIM, FODRSIM and FODRAWIM), whatever IADSORBIM is, through the new last arguments `zodrawim` and `fodrawim`; this corrects the "Not supported: IZODIM/IFODIM 4" stated earlier in this row, which still holds without A-W_ADSORBIM. With option 4 USG-T 2.8.1 reads the water rate (ZODRWIM, FODRWIM) and does not apply it, since it applies it only with options 1 and 3 (:1386, :1405), and it does not apply the soil rate without adsorption (:1335, :1354): a defect of USG-T 2.8.1, measured with the local build (the results do not change with them). Guards (`NotImplementedError`, a protection, not support): new, IZODIM/IFODIM 2 or 3 with A-W_ADSORBIM (`dpt2aw_adsorb.f` :739-741 and :759-760 use ZODRAWIM/FODRAWIM with option 2 or more, which `gwt2dptu1.f` sets only with option 4, :200-209, :226-235; the local builds of 2.8.1 and 2.7.0 stopped with a segmentation fault), on construction, on load and before the file is opened; kept, option 4 without A-W_ADSORBIM, option 3 without adsorption, A-W_ADSORBIM with IMCOMP > 0 and IHEAT=1. Each message states what the local gfortran builds of 2.8.1 and 2.7.0 on macOS did with that input and that the Windows executable was not measured. `write_file` warns with IZODIM/IFODIM=4: the local 2.7.0 build stops with IFODIM=4 (IFODIM=1 runs) and with IZODIM=4, which is not conclusive because it also stops with IZODIM=1. A-W_ADSORBIM in DPT, option 4 included, needs A-W_ADSORB in BCT: the immobile air-water decay uses IKAWI_FN and AREA_AWI of the mobile domain (`dpt2aw_adsorb.f` :739-741, :759-760), and USG-T allocates IKAWI_FN only with A-W_ADSORB (`glo2btnu1.f` :110-112); with a BCT package without A-W_ADSORB the local builds of 2.8.1 and 2.7.0 stopped with IZODIM 0, 1 and 4 alike; `write_file` now rejects that combination (Gap §16). Run with the local USG-T 2.8.1 build (`test_usgt_dpt_trnj.py`: FloPy file = hand-written file, sensitivity to ZODRAWIM, FODRAWIM and ZODRSIM with adsorption, and BCT chain decay with STOTIO and with SPTLRCTIM, where the daughter comes from the air-water decay of the parent, `dpt2aw_adsorb.f` :829, :848); with 2.7.0 these engine tests are skipped. Text written without option 4 is unchanged. Not handled: option 4 with adsorption in a chain decay engine test, IZODIM=1 written without a warning although the local 2.7.0 build stops with it (separate item), the Windows executable. |
| TIB | `TIB` | `MfUsgTib` | ✅ Full (authoring) | `glo2basu1.f` | Transient Ibound. Semantic `stress_period_data` authoring + `parse=True` load covering the full `GWF2TIB1RP` grammar: flow blocks (`NIB0` deactivate / `NIB1` activate / `NIBM1` prescribed-head, with `HEAD`/`AVHEAD`/bare-reuse) and transport blocks (`NICB0`/`NICB1`/`NICBM1`, with multi-component `CONC`/`AVCONC`/bare); `NIB0`/`NICB0` node lists via `U1DINT`; 3- vs 6-int header keyed to BCT presence; 0-based internal / 1-based file. From-scratch authoring, semantic write/reload, multi-node `U1DINT`, transport-conc, and explicit-rejection tests. `MfUsgTib.load` defaults to byte-exact raw round-trip (what `MfUsg.load` uses); `load(parse=True)` returns semantic data and falls back to raw on `U1DINT` `EXTERNAL`/`OPEN-CLOSE` rather than writing partial data. **Verified (Stage 4.1)** |
| TVM | `TVM` | `MfUsgTvm` | ✅ Full | `tvmu2.f` | Full semantic implementation (2026-05-20). HK/VKA/SS/SY/DDFTR/POR; transport-aware field counts; nper+1 boundaries; 20 autotests pass. **Verified** |
| GSF | `GSF` | `MfUsgGsf` | ✅ Full (authoring) | — | Grid Specification File (not solver input — consumed by post-processors / `UnstructuredGrid.from_gridspec`, so no Fortran reader). Stage 4.2: semantic `vertices` + `node_data` authoring and `parse=True` load — header (`UNSTRUCTURED`/`UNSTRUCTURED GWF`, validated), `nnodes`/`nlay`, vertex `(x,y,z)`, per-node `(node, xc, yc, zc, layer, vertices)`; 0-based internal nodes/vertices/layers, 1-based file ids; trailing line-2 gridgen flags preserved (default `(1,1)`). `from_grid(model, grid, top_zverts, bot_zverts)` writes the USG-T top/bottom doubled-vertex convention (single-surface `zverts` kept as legacy; per-vertex z required — the grid does not retain it); `from_disv_gridprops(model, disv_gridprops, top, botm, skip_degenerate=)` maps a MF6 DISV 2D template to a single-layer GSF (closing-vertex removal, degenerate-cell skip). Both accept `vertex_mode="shared"`/`"parsimonious"` (default; neighbours reuse vertex ids) or `"cell"`/`"nonparsimonious"` (unique top/bottom vertices per cell, 8 per quad) — the two GRIDGEN2GSF layouts (`gridgen2gsf.f90`, secondary ref; primary spec gwutil_a 2.17, line 2 = `NNODES NLAY IZ IC`). `to_grid()` delegates to `from_gridspec` (which now correctly accepts `UNSTRUCTURED GWF`). `load` defaults to byte-faithful raw round-trip; `parse=True` is strict (header exactly `UNSTRUCTURED`/`UNSTRUCTURED GWF`; `IZ IC` omitted or `1 1`; `inode` = `1..nnode` in order; trailing content) → raw fallback otherwise. Constructor validates header / `IZ IC`=`(1,1)` / contiguous-ordered node ids `0..nnodes-1` / `nlay >= max(layer)+1`. From-scratch authoring, write/reload, 0-based↔1-based, `to_grid`, invalid-ref, mode-exclusivity, top/bottom, DISV, vertex-mode, strict-header, IZ-IC, and inode tests. Companion utility `gridgen_to_gsf` (`flopy/mfusg/gridgen2gsf.py`, Stage 4.3) builds a GSF from a flopy `Gridgen` / `disv_gridprops` / `UnstructuredGrid` source (a non-interactive helper inspired by `GRIDGEN2GSF`; parsimonious mode compacts unused vertices; delegates to `MfUsgGsf`). **Verified (Stage 4.2 + follow-ups; Stage 4.3 utility)** |
| SFR | `SFR` | `MfUsgSfr` | Compatibility (DISU-validated) | `gwf2sfr7u1.f` | `MfUsgSfr` is the base `ModflowSfr2` plus data set 4g (see Gap §15); without BCT it reads and writes as the base class. Base MODFLOW-2005 class, **kept enabled**: `examples/data/freyberg_usg` is a DISU model that uses SFR and is loaded → written → run via the base class in `autotest/test_usg.py` (`test_freyburg_usg`/`_external`), so unstructured SFR is empirically supported. **Not** promoted to Full USG-T transport (no transport-coupled authoring/tests); **not guarded** (Stage 4.6A deliberately leaves SFR on the base class). CLN remains the preferred coupling. |
| STR | `STR` | base `ModflowStr` | Compatibility-only | `gwf2str7u1.f` | Base FloPy class, as registered by upstream FloPy; there is no USG-T-specific STR implementation and no USG-T transport support is claimed. `ModflowStr` reads and writes the node-based reach list of an unstructured grid, which with free format is the record USG-T reads (`gwf2str7u1.f:916-925`). The DISU example `usg_rch_evt_str.nam` (free format) loads and is rewritten with the same STR file as upstream FloPy (`autotest/test_usgt_str_disu.py`). **Known limitation (upstream defect, not fixed here):** with fixed format on an unstructured grid `ModflowStr` uses the field widths `3I5,F15.0,4F10.0` for the reach records, while the engine reads `3I10,5F10.0` (`gwf2str7u1.f:912-915`, `:927`), so such a file is read or written wrongly without a message. The Stage 4.6A guard (`MfUsgStr`) was removed in Stage 5.SMOKE and the name `flopy.mfusg.MfUsgStr` no longer exists; SUB and SWT keep their guards. |
| GAG | `GAGE` | base `ModflowGage` | Compatibility-only | `gwf2gag7u1.f` | Base class. **Loads via base in the Ex8 real model** (round-trip exercised there); USG-T-specific records not independently validated. Compatibility-only (Card 6). |
| FHB | `FHB` | `MfUsgFhb` | ⚠️ Partial | `gwf2fhb7u1.f` | **O13-C (USG-T 2.8.1 and 2.7.0):** `MfUsgFhb` is the base `ModflowFhb` plus the USG-T keyword STAIRCASE on record 1, registered in `MfUsg` for FHB (was Compatibility-only with the base class). `staircase=True` writes the keyword at the end of record 1; `staircase=False` writes the same bytes as the base class (Ex8 rewrite kept). `load` reads the keyword as URWORD does (`gwf2fhb7u1.f` :46-72): any letter case, after other words, quoted, after `#` lines, while the word before ends at column 197 or before. With STAIRCASE USG-T holds each flow rate and head from its time in BDTIME until the next time instead of interpolating; the value given for the last time is never used. `ValueError` when `staircase` is not a bool (construction and write) and, before the file is opened, when record 1 is so long that USG-T would not read the keyword. With ATS (`MfUsgOc` with ATSA, NPTIMES or NPSTPS) and STAIRCASE, USG-T 2.8.1 and 2.7.0 compute a negative time step and still report normal termination when NFLW = 0, NBDTIM = 1 or all stress periods are steady state with IFHBSS = 0: `write_file` raises `NotImplementedError` (a protection, not support) in exactly these cases, except a single steady-state stress period in a model without a BCT package (one time step, same result with or without the keyword, measured with both builds). With a BCT package (any ITRNSP, also 0) that single-period case is rejected too: with a first DELTAT shorter than PERLEN both builds computed a negative second step and ended at DELTAT (DIS and DISU); the rejection with DELTAT >= PERLEN comes from reading the USG-T source (a step that does not converge is cut and the next one can then be negative), not measured, and with DELTAT >= PERLEN and convergence no negative step was measured. Without a DIS or DISU package only NFLW = 0 and NBDTIM = 1 are checked. "All steady state" follows `dis.itrss` (USG-T 2.8.1 rule); USG-T 2.7.0 runs right with steady-state and TRTOSS periods only, which `MfUsgDis`/`MfUsgDisU` do not accept. Not detected: an ATS set up with the base `ModflowOc`, and a BCT file listed in the name file without a BCT package in the model; `load` does not check ATS. Run with local builds of USG-T 2.8.1 and 2.7.0 (`test_usgt_fhb_staircase.py`: hand-written file = FloPy rewrite = API build, plus sensitivity to the keyword): DIS and DISU (API), transient, steady state with IFHBSS 0 and 1, mixed periods, NBDTIM = 1, flows only, heads only, ATS with flows, fixed-format BAS, the keyword at columns 197 and 198, comment lines, CRLF, and the guarded cases (negative step with both builds). Inherited from `ModflowFhb` (separate items for upstream FloPy): an unstructured file with flows (NFLW > 0) does not load, auxiliary variables (NFHBX1, NFHBX2) are dropped, IFHBUN other than the FHB unit and `load` without `ext_unit_dict` fail, conditions that stop the engine are not checked, and record 1 with commas (`3,1,1,0,0,0,0` or `0,STAIRCASE`) fails to load with a `ValueError` from `int()` although USG-T reads it. The 2.8.1 and 2.7.0 results are from local macOS builds; the tests of this row also pass on Linux and Windows in the fork CI, with the USG-T build it uses. |
| DRT | `DRT` | `MfUsgDrt` | ✅ Full (authoring) / Parameter-preserving (NPDRT, incl. activations + recipients) / Expanded valid write (list controls) | `gwf2drt8u.f` | Node-based DRT8. EL+COND, RETURNFLOW (inline single recipient `NR>0` or `SPREAD` multi-node `NR<0` via U1DINT), `CHANGEC`/`IDCHNGTYP` transport, AUX, `ITMP/-1` reuse; 0-based internal / 1-based file. Reads `SFAC`/`OPEN-CLOSE`/`EXTERNAL` list controls (expanded inline on write). `recipient_nodes` validated against the stress list. **Stage 4.5B: the spreading-recipient `U1DINT` block (`NR<0`) also reads `EXTERNAL <unit>` / `OPEN-CLOSE <fname>` (resolved via `ext_unit_dict`/`model_ws`, quote-aware, **free-format `(FREE)` only** — a fixed `FMTIN` raises `NotImplementedError`; expanded inline on write; unresolved `EXTERNAL` raises `NotImplementedError`).** **Stage 4.4D: `NPDRT>0` list parameters are now preserved** (load → write → reload keeps `NPDRT`/`MXL` in item 1, definitions with `NLST` drain rows + their RETURNFLOW recipients/spreading blocks, and per-SP `ITMP NP` + active names). DRT is internally consistent — definition and activation both use `PARTYP='DRT'` (`gwf2drt8u.f:135`/`:1108`), so active parameters are valid (unlike SGB); parameter value scales `COND` (`IPVL=5`). **Stage 4.6B: from-scratch `NPDRT>0` parameter authoring is now supported** — pass `parameters={name: {parval, data, ...}}` + `active_params={kper: [...]}` (ergonomic input: `data` array-like, `nlst`/`MXL`/`recipient_nodes` auto-computed; partyp defaults/validated `DRT`); normalize + validate before opening (ValueError, no partial file). `INSTANCES` still raises `NotImplementedError`; an activated `SPREAD` (`NR<0`) parameter round-trips structurally but is not execution-guaranteed (`NodDRT` not copied on activation). See `USGT_STAGE4_10_DRT_PARAMETER_AUTHORING.md`. **Unstructured only** — structured construction raises (use `ModflowDrt`); structured load delegates to base. See `USGT_STAGE4_04_PARAMETERS_DRT.md`. **Verified** |
| SUB | `SUB` | `MfUsgSub` (guards base `ModflowSub`) | Compatibility-only guarded | `gwf2sub7u1.f` | **Stage 4.6A:** USG-T items unvalidated; using SUB on an unstructured `MfUsg` model (load or authoring) raises `NotImplementedError` before any read/write. Structured `MfUsg` and plain `flopy.modflow.Modflow` unaffected. Not used by any target/example model. |
| SWT | `SWT` | `MfUsgSwt` (guards base `ModflowSwt`) | Compatibility-only guarded | — | **Stage 4.6A:** USG-T format unvalidated; using SWT on an unstructured `MfUsg` model (load or authoring) raises `NotImplementedError` before any read/write. Structured `MfUsg` and plain `flopy.modflow.Modflow` unaffected. Not used by any target/example model. |
| SGB | `SGB` | `MfUsgSgb` | ✅ Full (authoring) / Parameter-definition preserving + from-scratch authoring (NPSGB, no activations) / Expanded valid write (list controls) | `glo2sgbu1.f` | Specified Gradient Boundary. Node-based `(node, gradient)` list, AUX transport concentrations, `ITMP/-1` reuse; 0-based internal / 1-based file. Reads `SFAC` (inert on gradient per Fortran ISCLOC), `OPEN-CLOSE`, `EXTERNAL` list controls (expanded inline on write). **Stage 4.4C: `NPSGB>0` parameter *definitions* are preserved** (`PARAMETER NPSGB MXS` + definitions with `NLST` `NODE GRADIENT [aux]` rows; shared helpers in `_usgt_parameters.py`). **Stage 4.6C-B: from-scratch *definition* authoring** — pass `parameters={name: {parval, data, ...}}` (ergonomic input: `data` array-like, `MXS`/`nlst` auto, partyp defaults/validated `SGB`, AUX via dtype); normalize + validate before opening (`ValueError`, no partial file); `NP=0` written every period. **Active SGB parameters are unsupported**: USG-T 2.7 defines them as `PARTYP='SGB'` (`UPARLSTRP`, glo2sgbu1.f:97) but activates them as `PTYP='G'` (`UPARLSTSUB`, glo2sgbu1.f:185) — a type conflict (`parutl7.f:684/800`) that aborts the run — so per-SP `NP>0`, `active_params`, and `INSTANCES` raise `NotImplementedError`. Registered in `MfUsg.load()`. See `USGT_STAGE4_04_PARAMETERS_SGB.md` / `USGT_STAGE4_12_SGB_PARAMETER_AUTHORING.md`. **Verified** |
| QRT | `QRT` | `MfUsgQrt` | ✅ Full (authoring) / Parameter structural-preserving (NPQRT, not execution-guaranteed) / Expanded valid write (list controls) | `gwf2QRT8u.f` | Sink with Return Flow. Node-based `(node, q, rfprop)` + variable-length recipient-node lists (`NodQRT` via U1DINT), `CHANGEC`/`IQCHNGTYP` transport, AUX, `ITMP/-1` reuse. Reads `SFAC` (scales Q)/`OPEN-CLOSE`/`EXTERNAL` (expanded inline on write); `recipient_nodes` validated against the stress list. **Stage 4.5B: the recipient `U1DINT` block also reads `EXTERNAL <unit>` / `OPEN-CLOSE <fname>` (resolved via `ext_unit_dict`/`model_ws`, quote-aware, **free-format `(FREE)` only** — a fixed `FMTIN` raises `NotImplementedError`; expanded inline on write; unresolved `EXTERNAL` raises `NotImplementedError`).** `AUTOFLOWREDUCE` preserved. **Stage 4.4E: `NPQRT>0` list parameters are structurally preserved** (load → write → reload of definitions + recipient blocks + per-SP `ITMP NP` activations; `MXAQRT` covers the active total; `MXRTCELLS` reflects definition recipients). QRT is type-consistent (`PARTYP='QRT'` both sides, `gwf2QRT8u.f:183`/`:1118`), but **not execution-guaranteed**: the parameter value scales `QRTF(5)=NumRT` not `Q` (`IPVL=5`; a Fortran bug — `SFAC` scales `Q` at `ISCLOC=4`), and `NodQRT` is not copied on activation. **Stage 4.6C-C: from-scratch `NPQRT>0` parameter authoring is now supported** — pass `parameters={name: {parval, data, ...}}` + `active_params={kper: [...]}` (ergonomic input: `data` array-like, `MXL`/`nlst`/`recipient_nodes` auto, partyp defaults/validated `QRT`); normalize + validate before opening (`ValueError`, no partial file). **Structural only** — an activated parameter is not execution-guaranteed (caveat above). `INSTANCES` raises `NotImplementedError`. **Stage 4.5A: the inline `TRANSIENTQ` transient extraction-flow time series is supported** (load → write → reload + from-scratch authoring via `transientq_*`; overrides `Q`, not recipients); `TRANSIENTQ`+`NPQRT>0` and external-unit `TRANSIENTQ` data fail explicitly. Registered in `MfUsg.load()`. See `USGT_STAGE4_04_PARAMETERS_QRT.md` / `USGT_STAGE4_05_QRT_TRANSIENTQ.md`. **Verified** |

---

## Stage 3 status audit (2026-05-31) — final state

Final, post-Stage-3 classification of every package that is not a straightforward
tested `✅ Full`. This is the resolved disposition (all Stage 3 cards have
landed), consistent with the coverage table above.

| Package | Final state | Basis |
|---------|-------------|-------|
| DIS | ✅ Full | Foundational structured grid; authored across the suite, loaded in structured Ex* models. |
| DISU | ✅ Full | Unstructured grid; authored/loaded across the suite; `free_format_npl` is left unset on load (one line per free-format array; set it to wrap), tested in `test_usg.py` and `test_usgt_free_format_npl.py`. |
| CLN | ✅ Full | Circular/rect/`GENERAL_SEC`/`PROCESSCCF`/`ISHAPE` authoring + round-trip tests; Ex3 conduit models. |
| DPF | ✅ (intentionally not Full) | Stage 5.01: material arrays layer by layer per `GWF2DPFU1AR`, effective LAYCON, `TABRICH`/`BUBBLEPT` from BCF or LPF, default unit; Python regressions + confined executable check. D7 stages 1–2: double-precision `HNEWIM` with `DPIN`/`DPIO` and binary `HNEWIM` output (technically closed in Gate C, 2026-10-07; run with USG-T 2.8.1 only, 2.7 not run for D7; no full atomicity). Gaps keeping it not-Full: binary rules of the other DPF arrays; the CHD/immobile budget behaviour is characterized only for a small LPF/Richards case. |
| PCB | ✅ Full | `(node, iSpec, conc)` authoring + round-trip; dataset order verified vs Fortran; exercised via Ex transport models. |
| OC | ✅ (intentionally not Full) | OC Fullness Card A (Stage 4): broad authoring/round-trip now tested (BOOTSTRAPPING header on line 1, per-SP bootstrap toggles, layer-qualified actions, DDREFERENCE, CONC/BUDGET, ATSA). **Stage 4.7B: `ATSA` exe-verified.** Explicit gaps keep it not-Full: `SAVE IBOUND` solver-rejected by USG-T 2.7; FASTFORWARD/FASTFORWARDC + BOOTSTRAPPING execution = manual tier (external prior-run file); numeric→words rewrite (G05: ATS cases converted or rejected, Gap §13). See `USGT_STAGE4_OC_FULLNESS.md` / `USGT_STAGE4_18_EXE_VERIFICATION.md`. **O10-A:** more numeric ATS cases are converted (per-record NPTIMES, TIMOT cap, IBOOT/IBOOTSCALE, BOOTSTRAPPING, INCODE < 0, IHDDFL = 0, ICBCFL = 2) and run with USG-T 2.8.1 and 2.7.0; the rest stays refused (Gap §13). **O14-A:** NPSTPS that differs only in steady-state records and NPTIMES off in periods where TIMOT cannot act now load as words; NPSTPS that changes between transient records and the other mixed NPTIMES cases stay refused. Numeric OC with ATS records also loads with transport, CLN, DPF, fixed format and FASTFORWARD(C) with NPTIMES, with the limits of Gap §13 (fixed format only with ATS values that are exact in single precision). The status is not re-certified here. |
| EVT | ✅ (intentionally not Full) | EVT Fullness Card B (Stage 4): all NEVTOP modes (struct + unstruct), transport IETFACTOR 0/<0/>0, per-SP reuse authored + round-trip tested; IETFACTOR round-trip bug fixed; exe smoke added. **Stage 4.6F-A: NPEVT EVTR array parameters preserved + authored from scratch** (`parameters=`/`evtr_parm=`, PARAMETER line, INSTANCES; `expand_parameters=True` keeps legacy NPEVT=0). **Stage 4.6F-B: ETS zonal time-series deferred** — an ATS-coupled dynamic mode (external time-series superseding EVTR), fails explicitly per branch (authoring + load) with the full spec recorded. That one honest gap keeps EVT not-Full. See `USGT_STAGE4_EVT_FULLNESS.md` / `USGT_STAGE4_16_EVT_ETS_ZONAL.md`. **O9-A:** the `ETS` option with zones and an EVS series is written, loaded and run with USG-T 2.8.1 and 2.7.0; the Stage 4.6F-B deferral is closed (see the EVT row of the package table). The status is not re-certified here; with `ETS`, IEVT layers above 1 (DIS) and nodes above NIEVT (DISU) are refused. |
| MDT | ✅ (intentionally not Full) | MDT Fullness Card C (Stage 4): field order Fortran-audited; from-scratch authoring + round-trip tested for all main branches; fixed FRAHK/FRADARCY load, write_file(f=) crash, debug print; added option/length validation. Ex7 real-model round-trip/run kept. **Stage 4.7B: execution covered by the Ex7 models**; gaps kept manual tier (not-Full): chained-decay NTCOMP>MCOMP (tailored BCT setup) and AI1/AI2 (`SEPARATE_AI2`/`MULTIFILE_MD`) per-component binary outputs. See `USGT_STAGE4_MDT_FULLNESS.md` / `USGT_STAGE4_18_EXE_VERIFICATION.md`. |
| LAK | ✅ (intentionally not Full) | LAK Fullness Card D (Stage 4): from-scratch authoring + round-trip tested (no-transport, classic transport, TRANSPORTBOUNDARY (MCOMP + IHEAT = 1; MCOMP > 1 raises NotImplementedError since O12-B; with BCT FloPy warns, ENG-LAK-1), TABLEINPUT); six authoring bugs fixed; validation added; Ex8 real-model round-trip/run kept. **Stage 4.6D: multi-lake + sill/connectivity (datasets 7/8) authored from scratch + validated** (`sill_data` 1-based lakes, `IC>=2`, `ITMP>0` rule; 2 round-trip tests + 7 negatives). Gaps keeping it not-Full: `TABLEINPUT` table contents external; GAGE separate; multi-lake-with-sill from-scratch *execution* not exe-smoke-tested (manual tier). See `USGT_STAGE4_LAK_FULLNESS.md` / `USGT_STAGE4_15_LAK_MULTILAKE_CONNECTIVITY.md`. |
| GNC | ✅ | GNC unstructured ghost-node helper; verified. |
| TIB | ✅ Full (authoring) | Promoted in Stage 4.1: semantic `stress_period_data` authoring + `parse=True` load for flow (`NIB0/NIB1/NIBM1`) and transport (`NICB0/NICB1/NICBM1`) blocks; `load` default stays byte-exact raw round-trip, with raw fallback on unsupported `U1DINT` (`EXTERNAL`/`OPEN-CLOSE`). |
| GSF | ✅ Full (authoring) | Promoted in Stage 4.2: semantic `vertices`+`node_data` authoring + `parse=True` load (0-based internal / 1-based file), `from_grid` (requires per-vertex z), `to_grid()` via `from_gridspec`; `load` default stays raw round-trip. GSF is not solver input. |
| ETS | Parameter-preserving + from-scratch authoring (ETSR array) | Stage 4.4A: ETSR array parameters load → write → reload with syntax intact (`NPETS>0`, defs, per-period activation records, `INSTANCES`). **Stage 4.6C-D: from-scratch ETSR array-parameter authoring** (`parameters={name: {parval, clusters \| instances}}`/`evtr_parm`, auto `NPETS`/`nclu`, partyp validated `ets`, first period must activate; validated before opening, no partial file). Opt-in expanded fallback (`expand_parameters=True` → `NPETS=0`). `npets>0`/`evtr_parm` with no defs raises `ValueError`. See `USGT_STAGE4_04_PARAMETERS_ETS.md` / `USGT_STAGE4_14_ETS_PARAMETER_AUTHORING.md`. **O9-A:** NETSEG > 1 writes INSGDF from PXDP and PETM, and an ETSR parameter model runs with USG-T 2.8.1 and 2.7.0 (see the ETS row of the package table). |
| HFB | Parameter-preserving + from-scratch authoring (list) | Stage 4.4B: `NPHFB>0` list parameters load → write → reload with syntax intact (defs + `NLST` barrier rows + `NACTHFB` + active names). **Stage 4.6C-A: from-scratch `NPHFB>0` authoring** (`parameters=`/`acthfb_names`, auto counts, normalized + validated; structured + unstructured). `TRANSIENT_HFB`+`NPHFB>0` and `INSTANCES` still fail explicitly. See `USGT_STAGE4_04_PARAMETERS_HFB.md` / `USGT_STAGE4_11_HFB_PARAMETER_AUTHORING.md`. |
| DPT | Partial | **Stage 4.6E:** `A-W_ADSORBIM` immobile air-water adsorption authored/loaded/written for the array-only branches (`IAREA_FNIM ∈ {1,4}` × `IKAWI_FNIM ∈ {1,2}`); scalar/tabular branches (`IAREA_FNIM ∈ {2,3,5}`, `IKAWI_FNIM ∈ {3,4}`) raise a specific `NotImplementedError` before any shifted read. `DLIM` conditional correct. **Stage 5.DPT-B1:** read sequence with DPF, immobile CONCIM, option loading, unit number and handles; heat, SD_MASS_TR, immobile reactions and decay options 3/4 not supported yet. **O13-A:** decay option 4 with A-W_ADSORBIM written and loaded (`zodrawim`, `fodrawim`) and run with USG-T 2.8.1 (the local 2.7.0 build stops: `write_file` warns); options 2 and 3 with A-W_ADSORBIM, option 4 without it and option 3 without adsorption guarded; A-W_ADSORBIM needs A-W_ADSORB in BCT (checked by `write_file`). Output units registered, IDPTCON checks and option 4 rates that USG-T does not apply rejected: Gap §16. See the DPT row of the coverage table. |
| FHB | Partial | **O13-C:** `MfUsgFhb` (the base class plus the USG-T STAIRCASE keyword) writes and loads STAIRCASE as USG-T reads it, run with USG-T 2.8.1 and 2.7.0; STAIRCASE with ATS is guarded (`NotImplementedError`) where USG-T computes a negative time step; the limits of the base class stay (an unstructured file with flows does not load, auxiliary variables are dropped). See the FHB row of the coverage table. |
| SFR / STR / GAGE / SUB / SWT | Compatibility (SFR/STR/GAGE) · guarded (SUB/SWT) | Base MODFLOW-2005 classes; CLN is the project coupling. **SFR** kept enabled — DISU+SFR loads/writes/runs via base in `freyberg_usg` (`test_usg.py`). **STR** on the base class, as upstream — the free-format DISU example `usg_rch_evt_str` loads and rewrites (`test_usgt_str_disu.py`); fixed format on an unstructured grid is a known upstream defect. **GAGE** loads via base in Ex8. FHB is `MfUsgFhb` since O13-C (own row above). **SUB/SWT** guarded (Stage 4.6A): unstructured-`MfUsg` use raises `NotImplementedError`. |

Rule applied throughout: a package is labeled `✅ Full` only with a
Fortran-derived spec, from-scratch authoring tests, round-trip tests, and
explicit failure for unsupported modes. The `✅ (intentionally not Full)` rows
load/write correctly and are tested as noted, but are deliberately not promoted
(documented reason in the coverage table). No row is a pending TODO.

---

## Not applicable — solver and internal files

These Fortran files are solver internals, Fortran MODULE definitions, or utility
routines. They do not correspond to user-facing input packages and require no
FloPy class.

| Fortran file | Purpose |
|---|---|
| `glo2sms-u1.f`, `pcgu7.f`, `xmd.f`, `xmdlib_2.f`, `sparse.f` | Linear solvers (SMS, PCGU, XMD) |
| `mfusg.f` | Main driver, CUNIT registry, time-stepping loop |
| `utl7u1.f` | Array/token utility routines (U1DREL, URWORD, etc.) |
| `gmodules.f` | Global Fortran MODULE declarations |
| `gwf2bcf-lpf-u1.f` | BCF/LPF shared internals (TABRICH curves, LAYCON helpers) |
| `lak_gag_sfr_modules.f` | Fortran MODULE data structures for LAK/GAG/SFR |
| `cln2props1.f` | CLN property computation helpers |
| `disu2gncb1.f`, `disu2gncn1.f` | GNC unstructured helpers |
| `gwt2bndsu1.f` | Transport boundary budget kernel (not a package; called internally for WEL, GHB, DRN, DRT, QRT, EVT, ETS, RCH, RIV, LAK, PCB) |
| `glo2btnu1.f` | BCT core solver |
| `gwt2dptu1.f` | DPT solver |
| `density.f` | DDF solver |
| `tvmu1.f`, `tvmu2.f` | TVM interpolation engine |
| `dpt2aw_adsorb.f`, `gwt2aw_adsorb.f` | Air-water interface adsorption (exposed via BCT `A-W_ADSORB` option — implemented) |
| `parutl7.f` | PARAMETER keyword parser shared across packages |

---

## Known gaps within implemented packages

### Gap §1 — BAS6: niche options — RESOLVED

All previously-at-risk options are covered by programmatic write + load tests:
`UNSTRUCTURED`, `PRINTFV`, `CONVERGE`, `FREE`, `PRINTTIME`, `SHOWPROGRESS`,
`RICHARDS`, `DPIN`, `DPOUT`, `DPIO`, `SY-ALL`, and `STOPERROR`.

The two remaining niche options are now implemented (2026-05-30):

- `RICHARDS_HP`: Richards mode with pressure-head initial values. Implemented
  as `richards_hp=True`; it sets the effective Richards mode so BCF/LPF
  `LAYTYP=5` dependencies still hold. The BAS option-line cleaner now keeps
  `_` so `RICHARDS_HP` is not split into `RICHARDS HP`.
- `IHM [IUIHM]`: integrated-hydrologic-model coupling flag plus debug unit.
  Implemented as `ihm=True, iuihm=<unit>`.

The LPF Richards bug (LAYTYP=5 condition always False due to `Util2d.__eq__`) was
fixed (2026-05-20) — see `USGT_improvements.md`.

**Stage 5.02-B1 (LPF, USG-T 2.8.1 `gwf2bcf-lpf-u1.f`).** Per layer the reader
takes HK, HANI (`CHANI<=0`), VKA (DISU: only with `IKCFLAG=0`); SS when
transient; SY when transient and `LAYTYP!=0` after the `THICKSTRT` reset
(3198–3209, 3653/3918); VKCB when `LAYCBD!=0` (DISU: and `IKCFLAG=0`,
3676/3934); WETDRY when `LAYWET!=0` (3698/3950); the Richards arrays when the
effective LAYCON is 5 and `TABRICH` is off (3708/3955), where `RICHARDS` or
`RICHARDS_HP` turns every LAYCON!=0 into 5 (3334–3349); item 7 when any
`LAYWET!=0` (3286–3299); the connection array when `IKCFLAG!=0` (3974).
`MfUsgLpf` now follows these conditions. Not covered: LPF named parameters.

**Stage 5.02-B2 (BCF, USG-T 2.8.1 `gwf2bcf-lpf-u1.f`).** Item 1 is read in
free format or with `FORMAT(I10,F10.3,I10,F10.3,4I10)` when the BAS file has no
`FREE` option (91–113; IKCFLAG only on DISU; header options are not parsed from
a fixed-format line). In an F10.3 field without a decimal point in the mantissa
the last three digits are fractional even when an exponent follows (`-1E+30`
is read as `-1E+27`, `123E+2` as `12.3`); FloPy writes these reals with a
decimal point (`-1.E+30`) and fails before writing if a value cannot keep its
single-precision value within ten characters. LAYCON codes `10*INTERCELLT+LAYCON` are read with
`READ(IN,*)` or `FORMAT(40I2)` (231–237) and `RICHARDS`/`RICHARDS_HP` turns
every LAYCON!=0 into 5 (335–350). TRPY is read with `IKCFLAG=0` (353–361) and
DISU ANGLEX when some `|TRPY-1|>1e-6` (747–749). Per layer: SF1 when transient;
with `IKCFLAG=0`, TRAN for LAYCON 0/2 and HY otherwise, then VCONT
(`IKVFLAG=0`, all but the last layer) or KV (`IKVFLAG!=0`, every layer of a
multi-layer model); SF2 when transient and LAYCON is 2–5; WETDRY when
`IWDFLG!=0` and LAYCON is 1 or 3; the Richards arrays when LAYCON is 5 and
`TABRICH` is off (S 558–687, G 753–816); DISU connection array when
`IKCFLAG!=0` (819). `MfUsgBcf` now follows these conditions. Real
fixed-format models (Ex3, Ex4) rewritten by FloPy now run with the same heads
as the original files. Not covered: option detection when
loading fixed-format files, the free-format header precision of HDRY/WETFCT,
and an engine abort with transient models whose only convertible BCF layers
are LAYCON 5 (seen with hand-written input; cause not isolated).

### Gap §2 — BCF/LPF: TABRICH items 1c and 1d — RESOLVED

**Resolved.** `MfUsgBcf` and `MfUsgLpf` now author/load/write items 1c
(`IUZONTAB`) and 1d (`RETCRVS`) via the shared `flopy/mfusg/_tabrich.py`
helper. `RETCRVS` is an ndarray of shape `(nuzones, nutabrows, 3)`
(capillary head / saturation / relative permeability), read zone-outer /
row-middle as the Fortran does. For LPF the per-layer Richards arrays
(alpha/beta/sr/brook) are skipped under TABRICH, matching `ITABRICH/=0`.
Writing `tabrich=True` without both arrays fails explicitly instead of
emitting an incomplete file.

Original gap (for reference): when `tabrich=True`, the Fortran reads two
additional datasets after the standard array block:

- **Item 1c**: `IUZONTAB` — integer zone map array (one zone index per node)
- **Item 1d**: `RETCRVS(NUZONES, NUTABROWS, 3)` — tabular moisture-retention curves
  (one row per zone, NUTABROWS points, columns: water content / pressure head / conductivity)

FloPy reads and stores `TABRICH`, `NUZONES`, and `NUTABROWS`, but does not load
or write items 1c/1d. Writing `tabrich=True` produces a syntactically incomplete
BCF/LPF file that USG-T cannot run.

**Source**: `gwf2bcf-lpf-u1.f` lines that read `IUZONTAB` and call
`U2DREL(RETCRVS, ...)` in the TABRICH block.

### Gap §3 — WEL: ITMPCLN resolved

USG-T WEL writes a 3-token per-SP header `ITMP NP ITMPCLN` when CLN is active.
`MfUsgWel` now has focused tests proving from-scratch authoring of stress-period
rates on GWF and CLN nodes, correct `ITMPCLN` headers, AUX concentration output,
and 0-based internal node storage after reload. Connectivity, geometry, and
CLN-GWF links remain the responsibility of `MfUsgCln`.

### Gap §4 — CLN: PROCESSCCF, ISHAPE, and GENERAL_SEC resolved

CLN now supports the USG-T 2.7 features verified against `cln2basu1.f` and
`cln2props1.f`:

- `PROCESSCCF` / `ICLNGWCB` on the `OPTIONS` line.
- 9-field node-property records with `ISHAPE` when `NRECTYP>0` or
  `NGENSHPTYP>0`.
- `GENERAL_SEC NGENSHPTYP NGENTABROWS` plus per-type
  `(FDEPTH, FAREA, FWETPERI, FTOPWID)` tables.

Focused tests cover from-scratch authoring, file output, and reload.

### Gap §5 — DPF: SC2IM, Richards arrays, and IUZONTABIM resolved

DPF now matches the key conditional reads in `gwf2dpf1u1.f`:

- `SC2IM` is written/loaded only for layers where `LAYCON(K) != 0`.
- For `LAYCON(K)=5` with `TABRICH` off, `alphaIM`, `betaIM`, `srIM`, `brookIM`,
  and optional `bPIM` are written/loaded.
- For `ITABRICH != 0`, the immobile-domain `IUZONTABIM` node map is
  written/loaded before `IBOUNDIM`.
- Programmatic construction sets `model.idpf = 1`, so dependent packages see
  DPF as active.

Focused tests cover from-scratch authoring, file output, and reload.

**Stage 5.01 correction (USG-T 2.8.1 `GWF2DPFU1AR`, `gwf2dpf1u1.f` 111–191).**
The material arrays are read inside `DO 200 K=1,NLAY`: for each layer `PHIF`,
`DDFTR`, `SC1IM`, then `SC2IM` if `LAYCON(K)!=0`, then `alphaIM`, `betaIM`,
`srIM`, `brookIM` if `LAYCON(K)=5` and `ITABRICH=0`, plus `bPIM` if `IBPN>0`.
`IUZONTABIM` (one `NODES` record), all `IBOUNDIM` layers and all `HNEWIM`
layers come first, each complete. `MfUsgDpf` previously wrote and loaded the
material arrays property by property, so any multi-layer file was mis-read by
USG-T (confirmed with the executable) and two Richards layers did not even
survive a FloPy round-trip. Old multi-layer DPF files from this fork must be
regenerated; they are not detected or reinterpreted.

The conditions use the effective LAYCON of the flow package: BCF `LAYCON`
(already separated from the interblock code); LPF `LAYTYP` 0→0, 1–3→3, 4→4,
5→5, negative→0 with `THICKSTRT` and 3 without; then BAS `RICHARDS` or
`RICHARDS_HP` turns every LAYCON≠0 into 5 (`gwf2bcf-lpf-u1.f` 343–348,
3166–3179, 3345–3348). `TABRICH` and `BUBBLEPT` are taken from BCF or LPF.

DPF with Richards layers has comparative executable evidence (FloPy-written
and hand-written DPF files produced identical heads in an all-LAYCON-5 LPF
model, with and without `BUBBLEPT`).

**Budget with CHD cells (USG-T 2.8.1).** The 9–13 % flow-budget discrepancy of
those runs comes, in the case studied, from how the budget is printed:
`GWF2DPFU1FM` also applies the mobile-immobile exchange at CHD cells
(`IBOUNDIM!=0` and `IBOUND!=0`, `gwf2dpf1u1.f` 381/393) and `GWF2DPFU1BDS`
reports their IMMOBILE STORAGE, while the CONSTANT HEAD term
(`GWF2BCFU1BDCH`/`GWF2BCFU1BDADJ`, `gwf2bcf-lpf-u1.f`) only sums the flows
between cells. The case is small: LPF `LAYTYP=[5,5]` with BAS `RICHARDS`, a
1x3x2 grid, two CHD cells, recharge, DPF with LAYCON 5 and five 1-day steps.
Let `D = IN - OUT` be the printed rate residual of a step and `q` the signed
IMMOBILE STORAGE of the IDPFCB record summed over the CHD cells (negative
when water goes into immobile storage). In every step of that case `D`
coincides with `q` within 2e-4 L3/T (four printed decimals, single-precision
cell values), so the reconstructed residual `D - q` is of that order; the
printed percentage is `100 D / ((IN + OUT) / 2)`. A cumulative reconstruction
needs the rates integrated over the step lengths. This is a diagnostic
reconstruction: the engine budget is left as printed and FloPy applies no
correction. Whether the omission is intended has not been determined, the
result is not generalized to other DPF models or boundary types, and it has
only been run with USG-T 2.8.1.

Setting `IBOUNDIM=0` under the CHD cells closes the printed budget in that
case and the mobile heads coincide, but it removes the immobile domain at
those cells, i.e. it is a different model; it is only an option where that is
physically acceptable, and it is not shown to be equivalent in general
(particularly for transport). The executable tests
`test_usgt_exe_dpf_chd_*` and `test_usgt_exe_dpf_no_immobile_under_chd_*`
characterize this behaviour for the case above.

**D7 stage 1 — `HNEWIM` with BAS `DPIN`/`DPIO` (USG-T 2.8.1).** With
`IDPIN=1` `GWF2DPFU1AR` reads `HNEWIM` with `U1DREL8` (`gwf2dpf1u1.f` 131–157,
`utl7u1.f` 786–922), otherwise with `U1DREL`. `MfUsgDpf` now stores `hnewim`
as float64 when the model's BAS6 has `DPIN` or `DPIO` at construction (or,
for a direct `MfUsgDpf.load` before BAS6, when the BAS6 options line in
`ext_unit_dict` has them; the BAS6 handle position is restored). Rules:

- Text is written with 17 significant digits (`E24.16`). A uniform value is
  written as `CONSTANT` only if it is exact as REAL, because `CNSTNT` is REAL in
  `U1DREL8`; otherwise as `INTERNAL`. An explicit `how="constant"` with such a
  value is rejected. Multipliers are REAL (`A*CNSTNT`, `CNSTNT=0` means 1),
  also after assigning `cnstnt` to a layer or to the whole array; a loaded
  `CONSTANT` keeps its REAL value.
- Binary data are loaded only through a negative unit (`EXTERNAL -n` or a
  fixed-format negative `LOCAT`; `FMTIN`/`IPRN` optional): 52-byte header
  with REAL*8 `PERTIM`/`TOTIM`, then REAL*8 values per layer, without the
  multiplier (`U1DREL8` returns before applying it). Later data in a shared
  file are left unread; truncated data raise an error. A header written in
  the other precision is not always detectable. `OPEN/CLOSE … (BINARY)` and
  `EXTERNAL n … (BINARY)` with a positive unit are rejected for `HNEWIM`
  (USG-T 2.8.1 tries a formatted read with format `(BINARY)`).
- Before the DPF file is opened (or a caller's handle written), `write_file`
  rejects: `DPIN`/`DPIO` active with single-precision `hnewim` (DPF created
  before BAS6, or the option set later; create `MfUsgDpf` after `MfUsgBas`),
  and the invalid `CONSTANT` above. Clearing `DPIN`/`DPIO` later only warns (USG-T then reads REAL).
  Single-precision `Util2d`/`Util3d` layers are rejected under `DPIN`, also
  when they are assigned after construction (`dpf.hnewim[k] = Util2d(...)`,
  a list of `Util2d`, or `hnewim.util_2ds[k]`): `write_file` checks every
  layer, reports all single-precision layers and writes nothing. A float32
  ndarray passed as values is promoted exactly, which does not restore
  digits already rounded. Without `DPIN`/`DPIO` a float64 layer only warns.
- Executable tests (`DDFTR=0`, REAL*8 `IMMOBILE HEAD` output) show the values
  read for FloPy text, a hand-written binary record, fixed-format records and
  an irregular DISU grid. A custom `fmtin` with fewer digits is honored and
  rounds the values written.

**D7 stage 2 — binary `HNEWIM` output.** Layers with `format.binary = True`
are written, in layer order, to one file of the package (`<model>.hnewim.bin`,
under `external_path` if set) registered as `DATA(BINARY) n`, and read with
`EXTERNAL -n 1.0 (BINARY) -1` (fixed format: negative `LOCAT`). Per layer: 52
bytes of header with REAL*8 times and REAL*8 values under `DPIN`/`DPIO`, 44
bytes and REAL values otherwise; `NSTRT`/`NNDLAY` are the global node range
of the layer and `ILAY` the layer. Text and binary layers can be mixed;
irregular DISU grids are supported. The values written are the effective
ones (`CNSTNT` applied once) because the 1-D binary branch does not apply
the multiplier; the record multiplier is 1.0.

- Precision: REAL*8 records need float64 layers and REAL records float32
  layers; a layer of the other precision is rejected (FloPy does not round
  float64 values to write REAL).
- Destinations: before anything is written, the package compares the
  normalized destination (absolute, symbolic links resolved, case folded on
  case-insensitive file systems) with the name file, package files, output
  files and external files of the model, and with existing files. A taken
  name, or a file of another component (registered or not), is never
  overwritten and an entry of another component is never replaced: the next
  free `<model>.hnewim_<i>.bin` is used. A new file is created exclusively.
  Units avoid package, output and external units.
- Ownership: the instance remembers the identity (device and inode) of the
  file it created and the name-file entry it created, not only the path. A
  later write rewrites a destination only if it is still that regular,
  singly linked file and no destination of another component refers to it
  (the final open does not follow links and checks the identity again
  before truncating); a path replaced by a symbolic link or another file, a
  directory link that now resolves elsewhere, or a registered hard link
  makes the package use a free name instead. A normal rewrite keeps its
  file and unit; after a
  change of `external_path`, model name or workspace the new destination is
  used, the own stale entry is dropped and the previous file is kept. If
  another component takes the unit, its entry is kept and a new unit is
  used. Disabling binary output drops only the own entry; files are never
  deleted. A loaded package does not adopt the original file.
- `write_file()` registers the file in the model but does not rewrite the
  name file (`write_input()` does). Checks (precision per layer, number of
  values, text-layer records, folder, destination and unit) run before any
  file is written; there is no full atomicity: an I/O error after the binary
  file is written can leave it on disk and registered, and changes made
  concurrently by other processes are not fully excluded.

Still open: the other DPF arrays (`U1DREL`) keep the generic binary handling; BAS `STRT` under `DPIN` (`U2DREL8`/`U1DREL8`) is still
single precision; global float32 output formats are unchanged; USG-T 2.7 was
not executed for D7.

### Gap §6 — DPT: air-water interface adsorption immobile domain (Stage 3 Card 3)

**Decision (Stage 4.6E): array-only branches implemented; scalar/tabular
branches kept as explicit `NotImplementedError`.**

Fortran-derived spec (`gwt2dptu1.f` option block + `dpt2aw_adsorb.f`
`AW_ADSORBIM1AL/RP1/RP2`): the DPT option line carries
`A-W_ADSORBIM IAREA_FNIM IKAWI_FNIM`, then a cascade of conditional reads:

- If `IAREA_FNIM==5` or `IKAWI_FNIM==4` (tabular): `NAZONESIM NATABROWSIM`, a
  per-node zone map `IAWIZONMAPIM` (`U1DINT`, NODES), and tabular area / K_AWI
  arrays. **Deferred** — `NotImplementedError`.
- `IAREA_FNIM==1`: `AWAMAXIM(NODES)`; `==4`: `AWAREA_X2IM/X1IM/X0IM(NODES)`
  (**implemented**, RP1, after heat); `==2` grain diameter / `==3` `ROG_SIGMA`
  constant (**deferred**).
- Langmuir isotherm arrays `ALANGAWIM(NODES,MCOMP)`, `BLANGAWIM(NODES,MCOMP)`
  (RP2, per species before `ADSORBIM`) for `IKAWI_FNIM ∈ {1,2}` (**implemented**;
  `==1`/`==2` share the file layout). `==3` (Brusseau, `SIGMA_RT` scalar) and
  `==4` (tabular K_AWI) are **deferred**.

The implemented subset (`IAREA_FNIM ∈ {1,4}` × `IKAWI_FNIM ∈ {1,2}`) reads only
plain arrays — no zone map, scalar, or table — so authoring/load/write is exact.
The deferred branches raise a specific `NotImplementedError` naming the index
(authoring **and** load, the latter before any array is read, so subsequent
reads never shift). The DLIM conditional read correctly requires both `IDPF/=0`
and `IDISPIM/=0`, and is independent of this option. See
`USGT_STAGE4_06_DPT_AW_ADSORBIM.md`.

### Gap §7 — DRT: USG-T 2.7 transport extensions — RESOLVED

**Resolved.** `MfUsgDrt` (subclass of `ModflowDrt`) implements the node-based
DRT8 unstructured format with the USG-T extensions:

- `CHANGEC` / `IDCHNGTYP` per-cell return-flow concentration-change type.
- `RETURNFLOW` recipient nodes: a single inline recipient (`NR>0`) or a
  `SPREAD` multi-node spreading ground (`NR<0`, recipients via a `U1DINT`
  block written immediately after the drain line). `MXSPREADNDS` is
  recomputed from the data on write.
- AUX concentration variables and `ITMP/-1` stress-period reuse.

`NPDRT>0` (named parameters) are **preserved** (Stage 4.4D): definitions +
activations + per-row recipients round-trip; `MXADRT` is sized to the active
total per period. From-scratch `NPDRT>0` authoring is supported (Stage 4.6B;
`parameters=`/`active_params=`, auto counts; no-defs → `ValueError`); parameter
`INSTANCES` still raises `NotImplementedError`. Activated SPREAD (`NR<0`)
recipients are
structural-round-trip only, not execution-guaranteed (USG-T copies `DRTF` but
not `NodDRT` on activation). Structured (DIS) models delegate to the base
`ModflowDrt`. Return-flow node lists with `EXTERNAL`/`OPEN/CLOSE` control
records are not supported (explicit failure). See
`USGT_STAGE4_04_PARAMETERS_DRT.md`.

### Gap §8 — ETS: parameter preservation (RESOLVED for ETSR, Stage 4.4A)

USG-T ETS supports named parameters (`NPETS > 0`) for the ETSR array. FloPy now
**preserves** them: `MfUsgEts.load` keeps the parsed parameter definitions
(`self.parameters`) and the per-period active-parameter records
(`self.evtr_parm`), and `write_file` re-emits `NPETS>0` in item 2a, the
definition blocks, and the activation records (with `INSTANCES`), while
ETSS/ETSX/IETS/PXDP/PETM stay plain arrays. USG-T reads `NPETS` from item 2a
(`UPARARRAL` is called with `IN=-1`, so there is no `PARAMETER` line). The
shared write helper is `flopy/mfusg/_usgt_parameters.py`, reusing
`ModflowParBc` as the parser.

From-scratch ETSR parameter *authoring* is now supported (Stage 4.6C-D): pass
`parameters={name: {parval, clusters | instances}}` + `evtr_parm`; see
`USGT_STAGE4_14_ETS_PARAMETER_AUTHORING.md`. Remaining (keeps ETS not `Full`):
only the ETSR array can be parameterized (the Fortran limit), parametric
*execution* is not USG-T smoke-tested, and `npets>0`/`evtr_parm` with no
definitions now raises `ValueError`. The legacy expand path is still available
opt-in via `MfUsgEts.load(..., expand_parameters=True)` (writes `NPETS=0`). See
`USGT_STAGE4_04_PARAMETERS_ETS.md`.

### Gap §9 — HFB: parameterized barriers (RESOLVED via preservation, Stage 4.4B)

For non-parametric HFB, the implementation matches `gwf2hfb7u1.f`: static HFB
reads/writes `NHFBNP` rows once, and transient HFB reads `IHFBRD` for every stress
period, using `IHFBRD <= 0` as reuse/no-read and `IHFBRD > 0` as the flag to read
exactly `NHFBNP` rows.

Parameterized HFB (`NPHFB > 0`) is now **preserved**: `MfUsgHfb.load` keeps the
list-parameter definitions (`self.parameters`), the non-parametric barriers
(`self.hfb_data`), and the active-parameter names (`self.acthfb_names`); and
`write_file` re-emits the definition blocks, the non-parametric barriers, and the
`NACTHFB` + active-name records. Barrier rows are 0-based internally / 1-based on
file. Uses the shared list-parameter helpers (`UPARLSTRP`/`UPARLSTSUB`).

From-scratch `NPHFB>0` parameter authoring is supported (Stage 4.6C-A;
`parameters=`/`acthfb_names`, auto counts; no-defs → `ValueError`). Remaining
(keeps HFB not `Full`): `TRANSIENT_HFB` combined with `NPHFB>0` (the Fortran
would redefine parameters each stress period under `ITERP=1`) and parameter
`INSTANCES` (the Fortran aborts) still raise `NotImplementedError`. See
`USGT_STAGE4_04_PARAMETERS_HFB.md`.

### Gap §10 — EVS/RTS name-file entries: kept as opaque files (G03)

USG-T opens `EVS` (IUNIT 6) and `RTS` (IUNIT 9) as formatted, read-only input
(`SGWF2BAS8OPEN`). EVT with `ETS` and RCH with `RTS` read them as time-series
rows (`TSTART TEND FACTOR value(1..nzones)`; `gwf2evt8u1.f`, `gwf2rch8u1.f`,
`ATS1AJ` in `glo2basu1.f`), which needs ATS. FloPy had no class for these
types (`MfUsgRts` and `MfUsgEvs` exist since O7-A, but `MfUsg.load` still
keeps the entries opaque) and used to drop the entries from the name file on rewrite; USG-T then
stops when RCH/EVT read the series (unit 0).

`MfUsg.load` now keeps the `EVS`/`RTS` entries with any `load_only`
(`preserved_nam_entries`, read-only copies) and `write_input`/`write_name_file`
write them back once:

- Parsing follows URWORD: a name in single quotes can hold spaces and commas
  and is written back quoted. An unclosed quote, an empty name, a missing
  name or a line longer than 299 characters is rejected on load.
- Options `FLUSH` and `NO-ARCHIVE` are kept; other options are dropped with a
  warning (`SGWF2BAS8OPEN` does not use them for an input file).
- A unit <= 0 or a missing file warns on load and is rejected on write, in
  every mode, before any file is written.
- An EVS/RTS unit shared with another entry of the original name file
  (another EVS/RTS, a package, DATA or an output) is rejected on load, with
  the unit, types and line numbers, before the unit-keyed name-file reader
  would keep only one of them. Shared units between other types keep the
  previous behaviour.
- Same workspace: the path is written as it was; the files are not touched.
- New workspace: a relative path inside the original workspace is copied to
  the same relative path, with exclusive creation; an identical destination
  is left as is (bytes and mtime); a different one raises before any package
  or the name file is written.
- An absolute path, or a relative path outside the original workspace, is
  written as an absolute reference and not copied (warning): the model
  still depends on that file.
- Units and files are checked against what the name file lists (LIST, the
  name file, package entries, entries skipped by `load_only`, DATA and
  outputs as written, i.e. outputs by basename) and between EVS and RTS,
  with resolved paths (case-insensitive on macOS/Windows), from
  `write_input` and from a direct `write_name_file`, before writing.

Tested with hand-written fixtures (3-node DISU, ATS, RCH `RTS` 2 zones, EVT
`ETS` 1 zone): the control matches the analytical recharge/ET rates, step
ends and cumulative volumes with USG-T 2.8.1 and 2.7.0; removing the series
changes the results; dropping the entries stops the run; FloPy rewrites
(same and new workspace, RTS only, EVS only, both, quoted names) give the
same budgets and heads as the control.

Since O9-A `MfUsg.load` loads an EVS or RTS entry as `MfUsgEvs` or `MfUsgRts`
when `load_only` selects it, its owner was loaded with the series option (EVT
with `ETS`, RCH with `RTS`), and the file exists under a relative path inside
the workspace, with a name without blanks, commas or quotes, and without
options; `write_input` then rewrites the file. Any
other entry stays opaque, as described above. EVT with `ETS` now loads, so of
the limits below the first holds only for entries that stay opaque and the
second no longer applies to EVT.

Since O14-B the entries of packages skipped by `load_only` follow the same
rule as EVS/RTS: `write_input` writes each one with its unit and its path
as written in the name file, copies a file inside the original workspace
to the same relative path of a new workspace (never replacing a different
file) and refers to a file outside it by its absolute path. A package of
the same type added to the model takes the place of the entry. Checked
before any file is written: a missing file, a different file at the copy
destination, a destination folder that is a file, two entries with the
same file, and a name-file line longer than 299 characters. With a
skipped OC and a new workspace, a name-file entry whose path, read from
the new workspace, is still a file of the original model raises
`ValueError` before any file is written (USG-T, run in the new workspace,
would write heads and budgets over the output of the original model);
the error names the units and the ways to go on (load the OC, add an OC,
`remove_external`, or write in the original workspace). With other
skipped packages such an entry gives a `UserWarning` and the model is
written: FloPy cannot tell an output IxxxCB of a skipped package from a
file it only reads. Tested with local builds of USG-T 2.8.1 and 2.7.0
(`autotest/test_usgt_nam_skipped.py`). Limits: the options FLUSH and
NO-ARCHIVE of a skipped line are not kept; DATA entries that no loaded
package claims are not copied; files a skipped package reads with
OPEN/CLOSE are not copied; a name written with other letter case on a
file system that does not tell case apart is recognised only when both
files exist; an I/O error during the copies can leave files written.

Limits (open):

- The contents are not interpreted: no RTS/ETS grammar in RCH/EVT.
- Full load of EVT with `ETS` raises `NotImplementedError`. Writing RCH with
  `RTS` used to fail (G01/F39) and is fixed in G01; one-zone RTS rewrites
  were then checked with USG-T 2.8.1 and 2.7.0; multi-zone rewrites keep
  INRCHZONES since RCH-B2 (F42). The G03 rewrites were tested with RCH/EVT
  skipped by `load_only`. (Closed for EVT by O9-A, see above.)
- Entries skipped by `load_only` (e.g. RCH/EVT) are written by basename and
  are not copied to a new workspace (existing behaviour, separate item); the
  tests copy them when running in a new workspace. (Closed by O14-B, see
  below.)
- Not a transaction: a later error in another package or an I/O error can
  leave files already written or copied.
- Other types the name-file reader accepts are unchanged; `UZF` (active in
  USG-T, no FloPy class) is still dropped on rewrite (open finding).

### Gap §11 — DIS/DISU: TRTOSS stress periods (G06)

USG-T reads each stress-period record as `PERLEN NSTP TSMULT SS|TR|TRTOSS
[stofrac]` (`SGLO2BAS8ARDIS`, `glo2basu1.f`). `TRTOSS` runs the period as
transient (ISSFLG=0) and, with adaptive time stepping, ends it one step after
the storage rate falls below `stofrac` times the total budget rate
(`GWF2BAS7OT`, `ATS1AD`). FloPy used to load any flag other than `TR` as
`SS`, so `TRTOSS` and its fraction were lost on rewrite.

`MfUsgDis` and `MfUsgDisU` keep `steady` (bool per period) and add `trtoss`
(last argument; storage fraction per period, None/NaN = not TRTOSS, scalar or
`nper` values):

- `steady=True` -> `SS`; `steady=False` -> `TR`; `steady=False` + a
  fraction -> `TRTOSS`. A fraction on a `steady=True` period (also the
  default `steady=True`) is rejected.
- Load accepts `SS`/`TR`/`TRTOSS` in any case and the number syntax of URWORD
  (E/D/Q or no exponent letter, leading dot, sign, comma separator, word of
  at most 30 characters). `TRTOSS` without a fraction loads as 0.0 with a
  warning (USG-T reads 0.0) and is written as 0.0. Other flags, NaN/Inf
  words and values beyond the REAL range are rejected.
- The fraction is written as the shortest text that USG-T reads as the same
  single-precision value (`numpy.float32` of the value; a loaded value keeps
  the REAL value read from the file). Checked against a gfortran conversion
  with the URWORD rules (7014 words, incl. words next to a rounding tie, and
  5006 floats) and with the engine at a termination threshold (two adjacent
  REAL fractions ending at different steps keep their side on rewrite).
- `SS` and `TRTOSS` periods without any `TR` period are rejected on
  construction, load (at DIS/DISU, before LPF/BCF are read) and write:
  USG-T 2.8.1 then sets ITRSS=0 (storage arrays not read, `SC1(1)` used in
  the TRTOSS period), while USG-T 2.7.0 counts TRTOSS as TR and reads them.
- `steady`/`trtoss` are checked again before the file is opened.
- `period_type` and `itrss` are read-only views; `itrss` follows the USG-T
  2.8.1 rule (TRTOSS counts as neither SS nor TR), not 2.7.0.
- The former `Trtoss` argument of `MfUsgDis` has no effect and warns when it
  is set; use `trtoss`.

Tested (hand-written fixtures, DIS/DISU, LPF/BCF): termination one step
after the criterion with the USG-T message, `1e-6` ending later than `1e-3`,
TRTOSS without ATS = TR, a short TRTOSS that does not reach the criterion =
TR and different from SS, FloPy load + rewrite = hand-written control
(steps, times, budgets, heads) with USG-T 2.8.1 and 2.7.0; 2-layer LPF and
BCF with every period TRTOSS keep their storage arrays in place.

Limits (open):

- Early termination depends on ATS in OC; it is documented, not checked.
- FloPy times (`get_totim`) still use PERLEN; the actual end of a TRTOSS
  period is only known from the run.
- ITRSS differs between USG-T 2.7.0 and 2.8.1 when every period is TRTOSS
  (TRANSIENT vs COMBINED); storage is read in both.
- LAK with every period TRTOSS: `MfUsgLak` writes and loads NSSITR/SSCNCR
  as USG-T 2.8.1 reads them (ITRSS=-1) and warns that USG-T 2.7.0 reads
  THETA only (O12-B). DPF, CLN storage and transport with TRTOSS are not
  validated.

### Gap §12 — SMS: options, NUMTRACK records and REAL values (G04)

`SMS7U1AR` (`glo2sms-u1.f`, USG-T 2.8.1) reads the option words of record 1b
with URWORD (any case), the item-2 values BTOL, BREDUC and RES_LIM only when
NUMTRACK > 0, and every REAL through a single-precision REAL. `MfUsgSms`
used to turn `SHIFT` into `DAMPBOT`, drop lower-case options when there was
no preset, fail on NUMTRACK=0 records and on D exponents, and write REALs
with three significant digits.

`MfUsgSms` (constructor unchanged):

- keeps SOLVEACTIVE, DAMPBOT, SHIFT, TRUNCATEDNEWTON and
  TRUNCATEDNEWTONCUTOFF value in their order, in any case, with or without
  a SIMPLE/MODERATE/COMPLEX preset; other words of record 1b are ignored
  like in USG-T (labels);
- reads and writes BTOL, BREDUC and RES_LIM only when NUMTRACK > 0;
- reads REALs with E, D or Q exponents; writes 9.2e when that keeps the REAL
  value (existing files unchanged), otherwise the shortest text USG-T reads
  as the same REAL (checked with a gfortran conversion following URWORD on
  words next to rounding ties, incl. TRUNCATEDNEWTONCUTOFF);
- rejects missing, non-finite or out-of-range REALs before the file is
  opened, and names the SMS field;
- `STRESSPERIODSETTINGS` (O11-A): the PERIOD blocks are read and written
  like SMS_PERSP_READ and SMS_PERSP_APPLY (`glo2sms-u1.f`, USG-T 2.8.1)
  through `stress_period_settings`, `{kper: {word: value}}` with zero-based
  kper and the 14 words of the engine. Blocks start after the lines the
  solver records take (PCGU one line also with a preset, IMS one line
  without one). Only a line of spaces is blank; a line of tabs or commas is
  not. Rejected with ValueError, on load and before the file is opened on
  write: a period out of range or not an integer, an unknown word, a value
  that is missing (USG-T reads 0.0 without a message) or not a number,
  MXITER <= 0 and an INTEGER word outside the INTEGER range after NINT of
  the single-precision REAL. Warnings: ITER1, HICLOSE or RCLOSE <= 0 and a
  MXITER above record 1b, with what each solver does; the first line that
  is not BEGIN ends the reading, as USG-T ignores the rest of the file, and
  that part is not written again. On load FloPy is stricter than USG-T in
  one case, so that blocks are not lost without a message: the option word
  in record 1b after a comment character, between apostrophes, glued to
  other text or with letters other than a-z raises ValueError. When the
  option is added on write it goes before the other record 1b options. With
  ATS the SMS value wins over the OC solver words; without ATS an OC value
  applies from the next time step to the end of the stress period. USG-T
  2.7 ignores the option and the blocks (warning on write) and has no IMS
  solver. Tested with hand-written files and local builds of USG-T 2.8.1
  and 2.7.0: load, rewrite, API build, sensitivity by group of words and
  the guard probes; the sensitivity tests compare two runs of the same
  binary. Not handled: the IMS record without a preset, LINMETH 4 (USG-T
  has no solver for it), record 1b beyond column 200, lines of 400
  characters or more, words between apostrophes in the blocks, HCLOSE <= 0
  in a block (no check), and the option word after a comment character in
  `options2` given through the API (checked on load only). USG-T reads
  bytes and FloPy decoded text, so a word with a letter outside ASCII is
  judged by how the file was decoded: read as cp1252, the default on
  Windows, such a word in record 1b is not the option for FloPy either,
  and the file loads without it, as USG-T runs it.
- `SOLVEROUTPUTFILE n` warns on load and is not kept (the separate solver
  output is not written).
- load and write check the option words the same way: split on spaces,
  tabs and commas like URWORD, every TRUNCATEDNEWTONCUTOFF value is checked
  (repeated cutoffs are kept in order; a cutoff with no word after it is
  read as 0.0, like USG-T), so `options2` changed through the API is
  checked before the file is opened.

Tested with hand-written models (DIS and DISU, LPF and a confined BCF,
Picard and Newton, XMD and PCGU, presets incl. SIMPLE + PCGU, NUMTRACK 0 and
20): a FloPy rewrite gives the same engine echo, option messages, outer
iterations, times and heads as the hand-written control, with USG-T 2.8.1
and 2.7.0. The SHIFT cases with PCGU reproduce an abort or the same dry cells
(behaviour kept, not a usable model).

The REAL helpers are shared with the DIS stress-period records
(`flopy/mfusg/mfusgdis.py`, Gap §11).

---

### Gap §13 — OC: ATS, NPTIMES/TIMOT and numeric ATS records (G05)

USG-T 2.8.1 (`glo2basu1.f`) turns ATS on with `ATSA`, `NPTIMES` or `NPSTPS`
on the first OC record (URWORD stops scanning options once a word ends at
column 198), reads the NPTIMES output times TIMOT right after that record
as DOUBLE values with a list-directed READ (any number of lines, blanks,
tabs or commas) and stops when they do not increase by more than
TMINAT=1.0E-10. With ATS, output control is read once per stress period:
the time step of a PERIOD record is skipped and DDREFERENCE is read only
right after the period number. Numeric OC reads, per period, the ATS1RP
record DELTAT TMINAT TMAXAT TADJAT TCUTAT NPTIMES NPSTPS IBOOT IBOOTSCALE;
its NPTIMES and NPSTPS replace the first-line values, values below the
ATS1RP limits get defaults, DELTAT is limited by TIMOT and set to PERLEN in
steady-state periods. The word form (SGWF2BAS7N) does none of this.
`MfUsgOc` used to write numeric ATS records as literal `{float(...)}`
text, read TIMOT as integers (decimals lost, then a write error), write
TIMOT twice (pushing NPSTPS past column 200, where USG-T ignores it) and
round ATS parameters to four digits.

`MfUsgOc` (constructor unchanged):

- reads TIMOT like USG-T (decimals, E/D/Q exponents, several lines, commas)
  and writes it once after the first line with its DOUBLE value; repeat
  counts, null values, `/`, NaN/Inf, values beyond NPTIMES and OC records
  where times are expected are rejected; options USG-T does not scan on the
  first record are ignored on load (files written by older FloPy);
- turns ATS on with nptimes or npsteps (load and write); a words OC file
  whose first word is NPTIMES, NPSTPS or ATS is rejected (USG-T stops);
- keeps the text of DELTAT, TMINAT, TMAXAT, TADJAT and TCUTAT once it is a
  REAL USG-T reads; name and value are separated like URWORD (blanks, tabs
  or commas, any case) on load and in the check before writing (HCLOSE and
  BTOL are still written with four digits);
- with ATS writes `PERIOD k [DDREFERENCE]` without STEP, and rejects on load
  and write a stress period given twice or out of order and DDREFERENCE
  after STEP; without ATS the records are unchanged;
- checks nptimes, npsteps, TIMOT (count, one-dimensional, finite, gap) and
  the ATS blocks before the file is opened;
- converts numeric ATS records of free-format flow models to words with the
  values USG-T uses (ATS1RP defaults, DELTAT at or above PERLEN in
  steady-state periods, cut to PERLEN by USG-T); an NPSTPS common to all
  records becomes npsteps, 0 meaning no output cadence (a numeric file with
  NPSTPS 0 makes USG-T evaluate MOD(KSTP,0), whose result depends on the
  platform: the conversion is compared with a words control, not with that
  file). Rejected (NotImplementedError): per-period NPTIMES different from
  the first line (also records with five values), NPSTPS that changes,
  IBOOT/IBOOTSCALE other than 0, INCODE < 0, ICBCFL = 2, IHDDFL = 0 with
  head or drawdown flags, DELTAT limited by TIMOT or TIMOT read beyond
  NPTIMES+1, fixed format, transport, CLN, DPF, FASTFORWARD(C) and
  BOOTSTRAPPING.

Tested with hand-written models (DIS and DISU, words and numeric OC, TIMOT
integer/decimal/exponent/multi-line/60 values, NPSTPS, ATS parameters with
many digits, ATS1RP limits, steady-state PERLEN 5.0 and 0.1, three periods,
per-layer flags, controls without ATS): the FloPy rewrite of the OC file
gives the same heads/budget output times, time steps, budgets, convergence
and heads as the control, with USG-T 2.8.1 and 2.7.0. Not covered: numeric
OC with transport, CLN, DPF, FASTFORWARD or BOOTSTRAPPING; IHDDFL = 0 in
numeric OC without ATS (unchanged); fixed-format numeric ATS records.

Since O10-A the conversion of numeric ATS records covers more of what USG-T
reads; the list of rejected cases above and its "Not covered" sentence are
replaced by what follows. USG-T
reads one ATS record and one set of flags per stress period. Loaded as
words (free-format flow models):

- the record NPTIMES only switches TIMOT on (> 0) or off (<= 0): records
  all on load with the first-line NPTIMES and TIMOT, records all off load
  without them (TIMOT is still checked);
- a DELTAT that TIMOT caps is written as the cap, when the cap is a REAL
  value;
- a negative NPSTPS is its absolute value;
- IBOOT and IBOOTSCALE become BOOTSTRAP/NOBOOTSTRAP and
  BOOTSTRAPSCALE/NOBOOTSTRAPSCALE where they change, and BOOTSTRAPPING on
  the first line is kept (FloPy neither writes nor checks the head file it
  reads);
- INCODE < 0 reuses the head and drawdown flags of the previous period,
  also by layer; IHDDFL = 0 writes no head or drawdown action; ICBCFL = 2
  loads as COMPACT BUDGET without AUX; transport columns in the flags of a
  flow model are ignored.

Rejected (NotImplementedError):

- the word form cannot say it: a TIMOT cap that is not a REAL value
  (USG-T caps in double precision); ICBCFL other than 0 before the first
  ICBCFL = 2 (USG-T writes the earlier budget non-compact);
- not supported in general, because the word form has one NPTIMES and one
  NPSTPS for all periods: NPTIMES on in some records and off in others,
  and NPSTPS that changes between periods. Two cases of these would be
  representable and are refused too: NPSTPS that differs only in
  steady-state periods, and NPTIMES off only in periods where TIMOT would
  not cap DELTAT and no TIMOT not yet reached falls before the period end
  plus TMINAT;
- USG-T crashes: NPTIMES > 0 in a record when the first line gives no
  TIMOT;
- USG-T ends normally with wrong results: a first time step beyond
  NPTIMES+1 (the period is not simulated) and INCODE < 0 in stress period
  1 (no heads written);
- fixed format, FASTFORWARD(C), transport, CLN and DPF.

Known limit: when the run stops in a period with IHDDFL = 0 (a
steady-state period that does not converge, or a time step cut below
TMINAT), USG-T sets IHDDFL = 1 and writes, as the flags ask, the heads and
drawdowns from before the failed step; the word form writes none of them.

Tested with hand-written numeric files against their FloPy rewrite (heads,
cell-by-cell budget, time steps) with USG-T 2.8.1 and 2.7.0, on DISU models
of one and two layers in free format, with sensitivity controls. Not run
with an engine: a numeric file with NPSTPS 0 (USG-T evaluates MOD(KSTP,0))
and fixed format. The tests in the repository use no structured grid;
hand-written structured models of two and three layers were run outside
the tests, with the same result. Still open: NPSTPS that changes between
periods and NPTIMES on in some records and off in others (both need a
numeric writer); numeric OC without ATS, which keeps the
upstream behavior (a time step with INCODE < 0 loses its flags, IHDDFL = 0
still writes the head actions, ICBCFL = 2 loads non-compact); a words OC
with FASTFORWARD on the ATSA line loses it on load, and the writer puts
FASTFORWARD on its own line, which USG-T skips.

Since O14-A the two representable cases named above as refused load as
words:

- NPSTPS that differs only in steady-state records: the words take the
  NPSTPS common to the transient records (USG-T outputs every time step
  of a steady-state period);
- NPTIMES off in some records, when the words, with NPTIMES on in every
  period, act the same in those periods in any case: up to the last such
  period no time step can reach two pending TIMOT, and the first TIMOT
  not reached for certain before a period with NPTIMES off is beyond its
  end plus TMINAT and, in a transient period, beyond the end plus TMAXAT
  plus TMINAT. A TIMOT within rounding of these limits is refused.

The check is wider than needed and refuses files where USG-T gives the
same results (two TIMOT reached in one time step, a TIMOT at the end of
a transient period with NPTIMES on followed by one with NPTIMES off and,
without RTS, ETS, FHB and QRT series, the TMAXAT limit). It takes a
steady-state period as a single time step; with a BCT file in the name
file (ITRNSP = 0) such a period can take more steps if the first one is
cut, and the TMAXAT limit is not asked for there (read from the source,
not measured). Tested with hand-written numeric files against their
FloPy rewrite with local builds of USG-T 2.8.1 and 2.7.0
(`autotest/test_usgt_oc_numeric.py`), including a flow model with a BCT
file and ITRNSP = 0. Still refused: NPSTPS that changes between
transient records and NPTIMES off where a TIMOT can be pending or act.

NPSTPS 0 in a numeric record: USG-T evaluates MOD(KSTP,NPSTPS) at every
time step (ATS1AD), also in steady-state periods, where the value does
not change the output. The three test files with a 0 in a record run
with the local macOS arm64 builds and are run only there; on Linux
x86-64 their engine test did not end normally in the fork CI. The words
FloPy writes for them hold no NPSTPS 0 and are compared with a
hand-written word control on every platform. A numeric file with NPSTPS
0 that FloPy loads may therefore not run as it is on other platforms.

---

Numeric OC with ATS records beyond free-format flow models (USG-T 2.8.1 and
2.7.0; macOS arm64 builds). `MfUsgOc.load` also converts to words:

- transport: USG-T reads ISPCFL after ICBCFL and six IOFLG values per layer
  (`glo2basu1.f` 3594-3671); ISPCFL = 0 writes no concentration and
  INCODE < 0 reuses the head, drawdown and concentration actions;
- CLN and DPF, which read nothing more in the OC file;
- fixed format: the ATS record is read with `(5F10.3,4I10)` as DOUBLE values
  and the flags and IOFLG with `(4I10)`, `(5I10)` or `(6I10)`, as Fortran
  reads them (implied decimals, exponents, blanks, short lines, and the
  sixth IOFLG value on the next line under `(5I10)`);
- FASTFORWARD(C) with NPTIMES when every record gives the NPTIMES of the
  first line, or none;
- ITRNSP 2 and 4 when some period saves heads (with ITRNSP 4 a record
  NPTIMES other than the one of the first line does not act: the heads are
  read at time 0 only, `mfusg.f` 316-321).

Hand-written files and their FloPy rewrite give the same time steps, heads,
drawdowns, concentrations, CLN and DPF heads, cell budgets and listing
budgets (`autotest/test_usgt_oc_numeric_write.py`). Every OC file that
loaded before is written with the same bytes.

Numeric OC with ATS records that the word form cannot represent is kept as
its lines (`MfUsgOc.ats_records`) and written back as it is: FloPy writes
the first line from the package attributes, then TIMOT and the lines of
each stress period (the comment lines USG-T skips before an ATS record are
kept). `write_file` checks again that the model and the attributes match
the records and that `load` would accept them. What this part says USG-T
does was measured with the local macOS arm64 builds of USG-T 2.8.1 and
2.7.0. Lifted this way (USG-T reads these files, and the hand-written file and its FloPy rewrite give the same
time steps, heads, concentrations and budgets,
`autotest/test_usgt_oc_numeric_records.py`):

- a DELTAT capped by TIMOT, or a fixed-format value, that is not a REAL;
- ICBCFL other than 0 before the first ICBCFL = 2;
- NPSTPS that changes between transient records;
- NPTIMES on and off in records where a TIMOT can be pending or act;
- with FASTFORWARD(C) or ITRNSP 2, a record NPTIMES larger than the one of
  the first line; FASTFORWARD(C) with NPTIMES on in some records and off in
  others;
- ITRNSP 2 or 4 without SAVE HEAD in any period.

Rejected, with the line, its stress period and the line as it is in the
file, when USG-T cannot read a line or reads it and then stops, and in the
cases below:

- USG-T stops (`ValueError`): a record with a value that is not a number,
  a comment where USG-T reads the record, the flags, IOFLG or TIMOT (a
  comment that does not start in column 1, or that follows fewer than 9
  values of a record), a blank line where it reads TIMOT, TIMOT that do not
  increase by more than TMINAT (1.0E-10 there), the end of the file, and a
  head unit below 1 (0 or negative) with ITRNSP 2 or 4, also in
  `write_file` (USG-T reads the heads from it; without them it saves no
  heads to a unit below 1, and in a file that loads as records a negative
  unit loads as no head unit);
- USG-T ends the run early, still with normal termination
  (`NotImplementedError`): a record NPTIMES smaller than the one of the
  first line with FASTFORWARD(C); a first time step beyond NPTIMES+1;
- USG-T crashes: NPTIMES in a record without TIMOT;
- the output of USG-T is undefined (`NotImplementedError`): INCODE < 0 in
  stress period 1 (IOFLG not set); NPSTPS 0 in a file that loads as
  records and a record with fewer than the 5 REAL values (USG-T reads the
  missing values as 0 and evaluates MOD(KSTP,0); a record with 4 values
  was measured to run like its control with the local macOS arm64 builds).

FloPy does not check whether the TIMOT and the time steps lead USG-T to a
negative time step or to a crash, in the word form or in the records. With
the local macOS arm64 builds of 2.8.1 and 2.7.0, USG-T printed the negative
time step in the listing and ended the run early with normal termination
(`mfusg.f` 300-306), and crashed on some files that load (a TIMOT equal to
the end of the second time step of a period; FASTFORWARD with a TIMOT equal
to the time read). NPSTPS < 0 on the
first line of a file that loads as records loads as 0: each record replaces
it before USG-T uses it (`glo2basu1.f` 1152-1153, ATS1RP 4235, ATS1AD
3266).

Limits of FloPy (USG-T reads these files, except some with a comma in a
fixed-format field; `NotImplementedError` unless noted):

- BOOTSTRAPPING with DPF or DPT;
- INCODE > 0 with XSECTION and more than one layer: USG-T reads one IOFLG
  line for all layers (measured), FloPy one per layer;
- a record NPTIMES smaller than the one of the first line with ITRNSP 2,
  rejected wider than needed (files measured with the same results are
  rejected);
- in free format, a blank line where USG-T reads an ATS record: USG-T reads
  every value as 0 (the default DELTAT, TMINAT, TMAXAT, TADJAT and TCUTAT,
  and NPSTPS 0);
- a comma in a fixed-format field (the ATS record, the flags or IOFLG):
  FloPy does not decide whether USG-T reads the line (measured: USG-T runs
  some of these files and stops on others, depending on where the comma is
  and what follows it);
- a REAL value beyond the REAL range (USG-T runs DELTAT 1.0E40);
- a fixed-format field FloPy does not read as a number under its format
  (`ValueError`, one message for all; gfortran reads some of them, such as
  an exponent letter without digits);
- in free format, a flag or IOFLG line with fewer leading integers than
  USG-T reads (4, and 5 and 6 with transport; USG-T goes on reading on the
  next line), also when a comment or `/` follows them (with `/` USG-T ends
  normally and keeps the earlier values, measured); an empty value between
  commas and a repeat count (`4*1`), which USG-T reads. A full line followed
  by a comment is loaded.

A steady-state record with NPTIMES on beyond the last TIMOT still loads:
USG-T reads TIMOT(KPER) beyond NPTIMES there and then sets DELTAT to
PERLEN. Not run on Linux or Windows builds before the CI of this change.

### Gap §14 — Voronoi grids to DISU (VORONOI)

`flopy.utils.voronoi.get_disu5_gridprops` and
`VoronoiGrid.get_disu5_gridprops` build DISU arrays (IVSD=0, IDSYMRD=0) for
one region without holes, extruded into contiguous layers with the same
plan view, for LPF flow. Source audited: USG-T 2.8.1. Run with USG-T 2.8.1
and 2.7.0 (linear flow, vertical series, two layers against an independent
solution) and on the Voronoi USG example (7,062 nodes); not run with 2.6.2.

Limits (open):

- Holes and separate regions are rejected; a `VoronoiGrid` built with holes
  does not cover its domain (`tri2vor`, separate item).
- Pinch-outs, different plan views per layer, LAYCBD, IVSD other than 0,
  IDSYMRD=1, CLN, GNC, anisotropy angles (CHANI other than 1) and DISU6 are
  not supported. Transport (BCT dispersion with vertical CL12) is not
  validated.
- Cell centers must be the Voronoi generators; gaps along the outer boundary
  are not detected.
- `MfUsgDisU` converts `ja` in place; `top`/`bot` are stored as float32; the
  `Gridgen.get_fahl` docstring is not corrected.

### Gap §15 — SMS IMS line, numeric OC without ATS, SFR 4g, fixed format and double-precision records

Checked against the USG-T 2.8.1 source and run with local macOS arm64 builds
of USG-T 2.8.1 and 2.7.0, each against a hand-written control file. Not run
with the official executables.

**SMS, LINMETH 5.** `MfUsgSms` writes and loads the eight fields of the IMS
solver line that USG-T 2.8.1 reads when LINMETH is 5 and no preset option is
given. USG-T 2.7.0 stops with any LINMETH 5. An INTEGER field the engine
cannot convert raises `ValueError` before the file is opened. FloPy rejects
some marginal forms the engine reads (a number with blanks inside
apostrophes, `Infinity`, a REAL beyond the single-precision range). Open:
an unknown option word makes FloPy omit the line; `SIMPLE,` in record 1a is
not loaded; changing a loaded IMS model to LINMETH 2 fails on write.

**OC, numeric without ATS.** `MfUsgOc` loads and writes `FASTFORWARD` and
`FASTFORWARDC` without NPTIMES in a model without ATS and resolves the target
period and step as USG-T does; a repeated `FASTFORWARD` takes the last one.
A target the engine does not reach (0 0, a step beyond NSTP) loads with a
`UserWarning`. A structured dual-domain model with `FASTFORWARDC` is
rejected: both local builds end abnormally with it. Open: `BOOTSTRAPPING`
with a CLN package built in memory does not write its CLN unit.

**SFR with transport.** `MfUsgSfr` reads and writes data set 4g (CONCQ,
CONCRUN, CONCPPT per species) for every segment when the model has BCT. In
the 2.8.1 source the values are read and echoed only. A missing 4g record
raises `ValueError` when the records reach the end of the file; with fewer
stress periods in the model than in the file it is read without notice, as
USG-T reads it. FloPy rejects forms the engine reads: a 4g record split in
two lines, a blank line before it, `3*5.0`, a `d` exponent and `/`. With
ISFROPT 2 or 3 the limits of the base loader apply from stress period 2.

**Fixed format (no FREE in BAS6).** BCT items 1a and 1b, the CHD, DRN, GHB
and RIV lists of DISU models, and TIB, TVM and PCB are written and loaded by
the columns USG-T reads; the format is taken from the BAS6 file of the name
file. A value that does not fit its columns raises `ValueError`; one that
fits with fewer digits gives a `UserWarning` naming the field. **Behaviour
change:** fixed-format PCB now also applies to structured grids, as USG-T
reads it; the rewritten PCB text of `Ex1_1D` and `Ex4` changes, with the
same values. A fixed-format BCT file whose item 1a was written free-style
is no longer loaded as free. FloPy rejects forms the engine reads: an AUX
`1.5D0`, a `#` line before ITMP in RIV, a PCB CONC with a `D` exponent,
without the letter or with a blank inside.

**Double-precision records.** DIS and DISU keep `top`, `bot` and `botm` as
float32 arrays, as upstream FloPy, with a double-precision copy that is
written only for a layer whose given values do not fit in float32 (a
float64 input, or a file loaded with more digits); arrays given as float32
are written with the same bytes as before. BCT writes CONC and IMCONC in
double precision with DPIN, and the heat line of item 1 with all its
digits; DPT writes CONCIM in double precision with DPIN or DPIO. In a
fixed-format record a float32 value keeps the digits of its FMTIN.

**Examples.** `autotest/test_usgt_examples_rewrite.py` copies each USG-T
example with the file names its name file cites, runs it as shipped, loads
and rewrites it with FloPy and compares the outputs of both runs. `Ex4`
is included since DPT registers its output units (Gap §16); the
`DualDomain.CIM` file that its folder ships is left out of the copy.

### Gap §16 — DPT: output units, A-W_ADSORB in BCT and decay rates that are not applied

Checked against the USG-T 2.8.1 source (`gwt2dptu1.f`, `dpt2aw_adsorb.f`,
`glo2btnu1.f`) and run with local macOS arm64 builds of USG-T 2.8.1 and
2.7.0. Not run with the official executables.

**Output units.** `MfUsgDpt` registers IPAKCB and IDPTCON as model outputs
when it is built or loaded, so the name file lists them and the outputs are
written in the model folder. **Behaviour change:** a model built in memory
that relied on the engine default file (`fort.NN`, no name-file entry) now
gets `<model>.cim` and `<model>.cbc`. On load, a DATA entry of the name file
for either unit is kept with its name and file type; a loaded IDPTCON unit
without an entry is not registered, so the model is written as it was read
(when another output already has that unit, it stays registered); a loaded
IPAKCB unit without an entry is registered as `<model>.cbc`. With
BCT MULTIFILE, USG-T writes `<root><species>_DPT.CON` and IDPTCON is only a
flag: the constructor does not register it. The registration follows the
`ipakcb` and `idptcon` given to the constructor and the BCT package the
model has then; changing them afterwards does not change the registered
outputs. An IDPTCON equal to IPAKCB, to the unit of the mobile
concentration file or to the unit of the head file shares that output:
USG-T writes both in one file, and FloPy accepts it.

**IDPTCON checks.** Without BCT MULTIFILE, `write_file` raises `ValueError`
before the file is opened when IDPTCON is the unit of a package of the model
or of the listing file (USG-T writes the immobile concentrations on that
unit, `gwt2dptu1.f` :2392, :2590, and the local builds did not end
normally), and when the registered IDPTCON output has another file type
than the one USG-T writes: REAL*8 binary with DPOUT or DPIO in BAS, binary
without CONC SAVE FORMAT in OC, text otherwise (:2422-2430, :2621-2629);
the local builds stop on the other type. A model built in memory with CONC
SAVE FORMAT needs the unit registered as text with `model.add_output_file`.
Neither check looks at whether the OC saves the concentration: with an OC
that never does, USG-T writes nothing on the unit and runs, and FloPy still
rejects the value. The upstream `ModflowBas` and `ModflowOc`, which have no
DPOUT, DPIO or CONC SAVE FORMAT, are read as not having them.

**A-W_ADSORBIM without A-W_ADSORB in BCT.** `write_file` raises
`NotImplementedError` before the file is opened: the immobile air-water
terms use arrays of the mobile domain that USG-T allocates only with
A-W_ADSORB (`glo2btnu1.f` :111-112), and the local builds of 2.8.1 and 2.7.0
stopped with that input. Construction and load accept it, so a loaded model
can be corrected before it is written.

**Decay option 4.** With IZODIM or IFODIM 4, USG-T 2.8.1 reads the water
rate, and the soil rate without adsorption, and does not apply them
(:1335, :1354, :1386, :1405). **Behaviour change:** `write_file` raises
`NotImplementedError` when one of those rates is not 0 in every cell;
before, the file was written. Construction and load accept it, so a loaded
file can be corrected (the rate set to 0) before it is written. The
air-water rate, and the soil rate with adsorption, are applied and not
checked.

**Total concentration (ICT in BCT).** USG-T 2.8.1 and 2.7.0 stop while
reading BCT with ICT = 1 ("OPTION CURRENTLY NOT AVAILABLE",
glo2btnu1.f :279-283) and do not read DPT. With ICT other than 0 and 1
they run the total-concentration branches of DPT, which apply no immobile
decay (:1409-1412; measured with IFODIM = 1: the results equal those
without decay) nor generation by parents (:1540-1543, not run). In the
runs with DPT, ICT = 2 also gave another solution than ICT = 0 without
any decay. Without DPT, ICT = 2 or -1 runs and ignores porosity,
adsorption and first-order decay of the mobile domain (glo2btnu1.f
:3666-3669, :3893-3896; measured with 2.8.1 and 2.7.0). With DPT and flow
the mass budget did not close (24.47 % discrepancy in one run; 0.00 % in
a run without flow).
**Behaviour change:** `MfUsgBct.write_file` raises `NotImplementedError`
for ICT = 1 and `ValueError` for values other than 0 and 1; before, the
file was written, as the official FloPy still does. Construction and load
accept them, so a loaded file can be corrected before it is written.
The check compares the value as given: in fixed format an `ict` of
`"0"`, 0.5 or 1e-9 was written as 0 before and is now rejected.
No test fixes the order of the check and the other write checks, and
the runs without DPT are not in a test.

**Open.** The guards
of the scalar and tabular A-W_ADSORBIM branches (`IAREA_FNIM` 2, 3, 5 and
`IKAWI_FNIM` 3, 4) have no engine run. With MULTIFILE, a file registered
on the IDPTCON unit stayed empty in the local runs; that was measured with
an output registered by the constructor, before the entry of a loaded name
file was kept, and not run again with it. The Windows and Linux executables
were not measured.

---

## Previously-missing packages — now implemented

### SGB — Specified Gradient Boundary (`glo2sgbu1.f`) — IMPLEMENTED

`MfUsgSgb` applies a specified hydraulic gradient at boundary nodes (distinct
from GHB, which specifies a head-to-head conductance). Node-based
`(node, gradient)` list with AUX transport concentrations and `ITMP/-1`
reuse; internal nodes 0-based, file 1-based. Registered as `"sgb"` in
`MfUsg.load()`, so SGB models are no longer silently skipped. `NPSGB>0`
parameter *definitions* are preserved and authorable from scratch (Stage
4.6C-B); active SGB parameters stay unsupported (the USG-T 2.7 `PARTYP='SGB'`
vs `'G'` Fortran type conflict aborts the run), so per-SP `NP>0`/`INSTANCES`
fail explicitly.

### QRT — Sink with Return Flow (`gwf2QRT8u.f`) — IMPLEMENTED

`MfUsgQrt` extracts water at sink nodes and returns a proportion to one or
more recipient nodes (analogous to DRT). Per-sink `(node, q, rfprop)` with
variable-length recipient-node lists (`NodQRT`, read/written via `U1DINT`),
`CHANGEC`/`IQCHNGTYP` return-flow concentration-change type, AUX, and
`ITMP/-1` reuse. `AUTOFLOWREDUCE` is preserved as an option. `NPQRT>0` list
parameters are structurally preserved (Stage 4.4E). **Stage 4.5A: the inline
`TRANSIENTQ` transient extraction-flow time series is now supported** — loaded,
written, and authorable from scratch via the `transientq_*` attributes (it
overrides `QRTF(4)=Q` each step; recipients are untouched). **Stage 4.6C-C:
from-scratch `NPQRT>0` parameter authoring is supported** (structural-only — an
activated parameter is not execution-guaranteed, see the QRT row above).
`TRANSIENTQ` combined with `NPQRT>0`, external-unit `TRANSIENTQ` data, and
parameter `INSTANCES` still fail explicitly. Registered as `"qrt"` in
`MfUsg.load()`. See `USGT_STAGE4_05_QRT_TRANSIENTQ.md`.

---

## Packages intentionally not implemented

| Package | Reason |
|---------|--------|
| STR, SFR | CLN is the preferred surface-water coupling for USG-T models in this project |
| MNW1, MNW2 | Replaced by CLN in USG-T applications |
| OBS, HOB, DROB, RVOB, GBOB, CHOB | Observation packages — low priority |
| UZF | Unsaturated zone flow. Potentially relevant but out of scope. Note: USG-T 2.8.1 reads it (IUNIT 55) and a `UZF` name-file entry is dropped on rewrite (open finding, not addressed) |
| IHM / SYF | Runtime coupling to external HSPF. No standalone input package needed |
| GMG, PCG, SIP, DE4 | Solvers not used with USG-T; SMS and XMD are the relevant solvers |

---

## Separate findings (not addressed)

- `MfUsgWel` on DISU writes `0` (no wells) for stress periods not given in
  `stress_period_data` instead of `-1` (reuse), unlike the structured WEL
  (found while building the G06 fixtures).
- `perlen` is stored as float32 in `MfUsgDis`/`MfUsgDisU`, while USG-T reads
  PERLEN in double precision.
- Engine: with SMS `SHIFT` the shift is also applied to constant-head cells
  (`INVSHIFTVECTOR` skips only IBOUND=0); in small PCGU models with CHD this
  ends in "CONSTANT-HEAD CELL WENT DRY" or in dry cells (USG-T 2.8.1 and
  2.7.0). FloPy keeps SHIFT as written.

---

## Future note (outside G03 and the current estimates)

- mod-PATH3DU support, after USG-T 2.8.1 conformance.

---

## Validation record

| Model | Grid | Version | Packages | Result |
|-------|------|---------|----------|--------|
| MD26 BC2 (real-world, ~112k nodes, 493 SPs) | DISU | USG-T 1.8 | BAS6, DISU, LPF, WEL, GHB, DRN, CHD, RIV, RCH, EVT, CLN, BCT, TIB, OC, SMS | Bit-for-bit identical on all budget columns (flow + transport) |
| Sóncor (real-world, ~19k nodes, 1382 SPs, 4322 TSs) | DISU | USG-T 2.7 ARM | BAS6, DISU, LPF, WEL, GHB, DRN, CHD, RIV, RCH, EVT, CLN, BCT (IDISP=2), DDF, OC, SMS | Bit-for-bit identical on LST, HDS, CON, CBB (7 record types) |
