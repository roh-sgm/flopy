# USG-Transport improvements on this fork

This fork of [modflowpy/flopy](https://github.com/modflowpy/flopy) carries
USG-Transport additions on `develop`, aimed at improving how
`MfUsg.load(...).write_input()` round-trips existing USG-T models, adding
from-scratch authoring for USG-T packages, and extending post-processing
utilities for transport output. Most changes are in `flopy/mfusg`; some
stages also change other modules (in Stage 5, for example,
`flopy/utils/util_array.py` and `flopy/utils/voronoi.py`). The sections below
describe the changes stage by stage; they are not a complete list of the
differences from upstream.

The real-model validations under "Validation" used USG-T 1.8 and 2.7 binaries
on structured and unstructured grids. Stage 5 sections state the Fortran
source they were audited against, the executables they were run with, if
any, and their limits.

These are incremental improvements on top of the USG-T work already in
upstream flopy. They live here while testing continues.

## What's added

### Stage 5.REUSE — RCH, EVT and ETS reuse between stress periods

- Audited against `GWF2RCH8U1RP` (`gwf2rch8u1.f`), `GWF2EVT8U1RP` (`gwf2evt8u1.f`),
  `GWF2ETS8U1RP` (`gwf2ets8u1.f`) and the recharge and evapotranspiration terms of
  the transport equation (`gwt2bndsu1.f`) of USG-T 2.8.1.
- `MfUsgRch.load`, `MfUsgEvt.load` and `MfUsgEts.load` keep the reuse read from a
  file: a period with a flag < 0 (INRECH in RCH; INSURF, INEVTR, INEXDP and INIEVT
  in EVT; the flags of the same arrays in ETS, with INIETS and INSGDF) has no
  data, so the file is written again with the same reuse. Before, the arrays
  were kept as data of every period and a file that reused them was rewritten
  with the arrays repeated; USG-T applies the RTS record and the EVT and ETS
  transport terms only when the array is read, so the rewritten file was not
  always the same model.
- `MfUsgEvt` and `MfUsgEts` take `inievt` / `iniets` as `MfUsgRch` takes `inirch`:
  < 0 reuses IEVT / IETS (both grids), >= 0 is the structured count written (on
  DISU the count is the array size). Load keeps the values read (structured: every
  period; DISU: the reuses).
- With transport (`MfUsg._transport_header()`), a new model writes the indicator
  array again in the periods without data, and a reuse or a structured count below
  NROW*NCOL read from a file is kept with a warning (`gwt2bndsu1.f` :3177-3182,
  :3220-3225); a structured count above NROW*NCOL raises `ValueError`. Without
  transport a count above NROW*NCOL is written as read.
- ETS on DISU keeps the NIETS shape of a period that reuses IETS (`gwf2ets8u1.f`
  :250).
- RCH on DISU with NRCHOP=2. USG-T sets RECH positions 1 to NIRCH on each read
  and keeps the others. A period that reuses RECH with fewer IRCH nodes is
  written, and USG-T applies by position the volumetric rate of the nodes of the
  period in which RECH was read (`gwf2rch8u1.f` :390-397). With more IRCH nodes
  than the last RECH read it is written when an earlier period read RECH for
  those positions. When no period read them `write_file` raises `ValueError`
  before the file is opened: USG-T allocates RECH without initial values (:151),
  so the result is not defined by the program. This guard is a protection, not
  support, and it is not backed by an engine run that shows a wrong result.
- A loaded package has no entries in `transient_2ds` for the periods that reuse
  an array (for example EVTR with keys 0 and 1 where there were 0, 1 and 2);
  `rech[kper]`, `ievt[kper]` and `.array` give the same values as before.
- Change from the limit stated in Stage 5.RCH-F41: a loaded file with RTS and a
  period that reuses IRCH and RECH is now reproduced on rewrite
  (`test_usgt_exe_rch_rts_rech_reuse_rewrite`).
- Upstream difference: `ModflowRch.load` and `ModflowEvt.load` keep the arrays as
  data of every period; they are not changed here. The upstream tests
  `test_usg_rch_evt_models*` now rewrite period 2 as a reuse, as in their input
  files.
- Shared FloPy code changed (U-6): `Util2d.array` no longer multiplies an integer
  (or bool) array by a 0 factor, as the MODFLOW-2005 and USG-T integer readers do
  not (U2DINT `IF(ICONST.EQ.0)`, `utl7.f` :735; USG-T 2.8.1 `utl7u1.f` :1018 for
  U1DINT and :1174 for U2DINT). An IRCH, IEVT or IETS array read with `INTERNAL 0`
  (or OPEN/CLOSE, EXTERNAL, a fixed control record or binary data with factor 0)
  now loads as the values in the file and is written with them and factor 1.
  Before, it was loaded as zeros; in the case run with a local USG-T 2.8.1 build
  (IRCH, DISU, NRCHOP=2) the rewritten model had no recharge. A CLN IBOUND read
  with a 0 factor in INTERNAL, OPEN/CLOSE, EXTERNAL or fixed form is also loaded
  as the values in the file; it has no binary form (U1DINT sets the array to the
  constant when the unit is 0 or less, `utl7u1.f` :987-991). Run with local USG-T
  2.8.1 and 2.7.0 builds (`test_usgt_int_factor.py`: hand-written file = file
  FloPy loads and writes again, in every control record form, plus sensitivity,
  on DISU, and on DIS for IRCH and IEVT). IETS on DIS is tested in load and write
  only (the local 2.8.1 and 2.7.0 builds stop on any IETS there, see ETS). Load
  and write tests with factor 0 also cover the other integer arrays of the USG
  packages (BAS IBOUND, DISU NODLAY/IAC/JA/IVC, CLN NNDCLN/IA/JA/IB0/ICBUND, BCT
  ICBUND/JPARENT/IAWIZONMAP, DPF, DPT, MDT, TABRICH, LAK, RCH IZNRCH).
- Not read as USG-T reads them (shared FloPy code, not changed): a 1-D integer
  array (U1DINT) read with a negative unit, which USG-T sets to the constant
  (`utl7u1.f` :987-991) and FloPy reads as binary data; a fixed control record
  with a blank factor field, which USG-T reads as 0 and `Util2d.load` rejects; an
  integer binary array, which FloPy writes with a header and `Util2d.load_bin`
  reads without one (not run with USG-T). `Util2d.__setitem__` applies a factor
  other than 0 and 1 twice.
- Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_reuse.py`: FloPy file =
  hand-written file, plus sensitivity): NRCHOP 1 to 3 with CONC and RTS, NEVTOP 1
  to 3 and NETSOP 1 to 3 on DISU; NRCHOP 2, NEVTOP 2 and NETSOP 1 on one-layer
  DIS; RECH reused on DISU with fewer IRCH nodes and with the positions of an
  earlier read (flow, CONC and RTS).
- Limits (load and write checked, no engine run): NRCHOP 3, NEVTOP 1 and 3 and
  NETSOP 3 on structured grids; a count INIEVT / INIETS below NROW*NCOL kept with
  the warning, and above NROW*NCOL without transport; the reuse of PXDP and PETM
  (INSGDF < 0). The reuse with NRCHOP 1 on structured grids has no test. ETS with
  NETSOP=2 on a structured grid is read and written only: the local USG-T 2.8.1
  and 2.7.0 builds stop at the IETS layer check (`gwf2ets8u1.f` :357 uses an NLAY
  that :192-193 does not take from the grid); this was not seen with the official
  executables.

### Stage 5.DPT-B2 — DPT SD_MASS_TR, SPTLRCTIM and immobile components with reactions

- Audited against `gwt2dptu1.f` (GWT2DPTU1AR) and `dpt2aw_adsorb.f` of USG-T 2.8.1.
- SD_MASS_TR. With the option the package has no DDTTR and reads DDTTRSD for each
  mobile species, after the decay arrays and before CONCIM (:137-158, :301-308,
  :590-600). `MfUsgDpt(sd_mass_tr=True, ddtrsd=...)` writes and loads it; `ddtrsd`
  takes a list or a one-dimensional array, as `concim` does.
- SPTLRCTIM. With CHAINDECAY and SPATIALREACT in the BCT package, DPT reads one
  SPTLRCTIM array per parent at the start of each component, immobile components
  included (:369-385). Both are checked against the current BCT package before
  the file is opened.
- Immobile components. USG-T 2.8.1 reads ADSORBIM, FLICHIM and the decay arrays
  (ZODRWIM, ZODRSIM, FODRWIM, FODRSIM) for the immobile components too, in the same
  species loop as for the mobile species (:364-634). The six per-species lists
  now hold one entry per component, mobile species first, as in BCT, and are
  built, checked, written and loaded in one loop over all components. Before,
  immobile components with reactions raised `NotImplementedError`.
- USG-T 2.7.0 does not know SD_MASS_TR and reads only CONCIM of an immobile
  component; it reads such a file out of order. `write_file` warns
  (`UserWarning`) when it writes SD_MASS_TR, SPTLRCTIM of immobile components or
  per-species data of immobile components; their engine tests run with 2.8.1 only.
- INPUTSAT: USG-T reads SIM before its array is allocated (`gwt2dptu1.f` :330
  against :362); the local 2.8.1 and 2.7.0 builds stop when they read the file.
  `write_file` writes it with a `UserWarning`. Not checked with the official
  executables.
- Guards (`NotImplementedError`, a protection, not support): IHEAT=1;
  IZODIM/IFODIM 3 without adsorption; A-W_ADSORBIM with immobile components
  (USG-T 2.8.1 reads their A-W data into arrays sized for the mobile species,
  `dpt2aw_adsorb.f` :60, :278). Not supported: IZODIM/IFODIM 4.
- Seen in the engine runs and not changed here: A-W_ADSORBIM in DPT without
  A-W_ADSORB in BCT stops the local builds (the DPT routine uses the A-W arrays
  of BCT, `dpt2aw_adsorb.f` :400-417) and FloPy does not warn; the SPTLRCTIM of
  an immobile daughter changes the CON record of the immobile component and not
  its CIM record (2.8.1).
- Run with local USG-T builds (`test_usgt_dpt_b2.py`, DISU model; FloPy file =
  hand-written file, plus sensitivity): SD_MASS_TR with mobile species, without
  DPF, reactions or immobile components (2.8.1); SPTLRCTIM with a mobile parent
  and daughter and one parent (2.8.1 and 2.7.0), with an immobile parent and a
  mobile daughter and with a mobile parent and an immobile daughter (2.8.1);
  immobile IADSORBIM, IZODIM and IFODIM 1, 2 and 3 (2.8.1). A hand-written file
  with SD_MASS_TR, SPTLRCTIM for one and two parents and the adsorption and decay
  arrays is loaded and checked array by array.
- Limits: the values 2 and 3 of the immobile IADSORBIM, IZODIM and IFODIM have
  the comparison with the hand-written file but no sensitivity test of their
  own. Load and write only, without an engine run: SD_MASS_TR with DPF flow,
  with immobile components, with reactions or with SPTLRCTIM, and SPTLRCTIM with
  two parents.

### Stage 5.CLN-T2 — CLN OPTIONS TRANSIENT records

- Audited against `CLN1RP` (`cln2basu1.f` :742-978) of USG-T 2.8.1. It is called in
  every stress period, the first one included (`mfusg.f` :203), and reads after the
  CLN IBOUND, STRT and transport data.
- `MfUsgCln(transient=True, transient_ibound=...)` writes, for each period, the
  counters NIB0 NIB1 NIBM1, the inactive nodes as one `INTERNAL 1 (FREE) -1` list
  and one line per node made active (NIB1) or prescribed head (NIBM1), with
  `HEAD h`, `AVHEAD` or no keyword. The form is the one of `MfUsgTib`, with CLN
  node numbers from 1 (`MfUsgTib` uses groundwater nodes from 0). Periods not
  given, or `{}`, are written `0 0 0`.
- `load` reads the records as USG-T does: the counters with a plain read (no
  comment lines; in free format missing words are 0; in fixed format the I10
  fields ignore blanks, as the local gfortran builds read them), the list with
  CONSTANT, INTERNAL, OPEN/CLOSE, EXTERNAL or a fixed control record (ICNSTNT 0
  does not multiply, as U1DINT), and the node lines after `#` comment lines; HEAD
  without a value is 0 and other words after the node are ignored. A count <= 0
  is none. An end of file before the last period raises `ValueError`.
- Checks before the file is opened (`ValueError`): records without the option,
  the option without records, periods outside the model, node numbers outside 1
  to NCLNNDS, and a node made active or prescribed while inactive without HEAD or
  AVHEAD. The last one follows the CLN IBOUND and the records; it is not applied
  when the model has a TIB package, because `GWF2TIB1RP` can change the IBOUND of
  CLN nodes (`glo2basu1.f` :3777-3779, :3821-3823). The CLN IBOUND it starts from
  is the one USG-T reads: an IBOUND read with INTERNAL and a 0 ICNSTNT is not
  multiplied (U1DINT, `utl7u1.f` :1018).
- Change from upstream: a CLN file with OPTIONS TRANSIENT and no records now
  raises `ValueError` on load.
- Limits: AVHEAD on a node with no active neighbour is not checked (USG-T stops,
  `cln2basu1.f` :862-871, :944-953); the HEAD or AVHEAD value of a node made active
  (NIB1) is read by both engines but its effect was not seen in the test model; a
  list read from EXTERNAL or OPEN/CLOSE is written inline (EXTERNAL and OPEN/CLOSE
  tested in load and write only, as are a list factor other than 0 and 1, extra
  words after the counters and a `#` outside column 1); quoted words in the node
  lines are not read as URWORD reads them; a fixed control record of the inactive
  node list with a negative LOCAT, which USG-T reads as a constant (`utl7u1.f`
  :987-991) and `Util2d.load` fails on; a HEAD value with an exponent without a
  letter (`1.0+1`), which USG-T reads with F30.0 (`utl7u1.f` :106) and `load`
  rejects. A CLN IBOUND with a 0 factor read with OPEN/CLOSE, EXTERNAL or a fixed
  control record is run with the engine (`test_usgt_exe_cln_ibound_factor0_forms`
  in `test_usgt_int_factor.py`).
- The CLN reader and the check read `Util2d.array` again, which no longer applies
  a 0 factor to an integer array (U-6, see RCH above).
- Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_cln_transient.py`): the
  FloPy file and a hand-written file in free and fixed format give the same
  heads, a changed record changes the result, and a file whose CLN IBOUND is read
  with `INTERNAL 0` runs the same after FloPy loads and rewrites it.

### Stage 5.BCT-B3 — BCT per-species data of immobile components and A-W_ADSORB

- Audited against `SGWT2BCT1S`/`SGWT2BCT1G` (`glo2btnu1.f`) and `gwt2aw_adsorb.f` of
  USG-T 2.8.1.
- Immobile components. The species loop `DO ICOMP=1,NTCOMP` (:1146, :1732) reads
  CHAINDECAY, ADSORB, FLICH and the decay arrays for every component but the
  temperature, so also for the immobile components. `MfUsgBct` now builds, writes
  and loads them: the per-species lists (`adsorb`, `flich`, `zodrw` ... `fodraw`,
  `nparent`, `jparent`, `stotio`, `sptlrct`) have mcomp + imcomp entries, the mobile
  species first; the file follows the order of the engine (mobile species,
  temperature, immobile components, each with its data before its concentration).
  `conc` and `imconc` are unchanged, and with IMCOMP = 0 nothing changes. Before,
  IMCOMP > 0 with any of these data raised `NotImplementedError`.
- With IMCOMP > 0, `jparent` holds USG-T component numbers from 1 to NTCOMP
  (mobile species, then the temperature with IHEAT=1, then the immobile
  components). The temperature number is accepted, as USG-T accepts it; this is
  read in the source and was not run.
- USG-T 2.7.0 reads only the concentration of an immobile component. It reads a
  file with per-species data of immobile components without an error and takes
  the first per-species array as that concentration. `write_file` warns
  (`UserWarning`) when it writes such data; the engine tests of these data run
  with 2.8.1 only.
- A-W_ADSORB. ALANG_AW and BLANG_AW are read unless IKAWI_FN=4 (`gwt2aw_adsorb.f`
  :263-264); they were tied to IAREA_FN, so with IAREA_FN 4 or 5 the file was short
  of arrays and with IKAWI_FN=4 it had arrays USG-T does not read. Now written and
  loaded: X2, X1 and X0 (IAREA_FN=4); SIGMA_RT (IKAWI_FN=3); NAZONES, NATABROWS and
  the zone map (IAREA_FN=5 or IKAWI_FN=4); the area tables (IAREA_FN=5) and the K_AW
  tables of each species (IKAWI_FN=4).
- Rejected before the file is opened (`ValueError`): IAREA_FN=3, which stops USG-T
  2.8.1 and 2.7.0 (`glo2btnu1.f` :119-122); IAREA_FN or IKAWI_FN out of range; missing
  A-W data; zone numbers outside 1 to NAZONES; tables of another shape; a
  per-species list shorter than the components.
- Guards (`NotImplementedError`, a protection, not support), each backed by a run
  with a local USG-T 2.8.1 build:
  - A-W_ADSORB with IMCOMP > 0. USG-T sizes the A-W arrays with MCOMP
    (`gwt2aw_adsorb.f` :19, :58, :70) and fills them for NTCOMP components; the
    concentration of the mobile species changed with the A-W data of the immobile
    component.
  - CHAINDECAY with SPATIALREACT, a CLN package and a component with more parents
    than MCOMP (only possible with immobile parents), checked when the file is
    written. USG-T reads SPTLRCT of the CLN nodes for the first MCOMP parents
    (`glo2btnu1.f` :2107-2118), uses it for every parent (:3932-3939) and does not
    initialize it (:418-422); the CLN results depended on the order of the parents.
    The guard also rejects the order in which the unread factors belong to
    immobile parents, which the local build computed consistently.
- Limits: the first column of an A-W table is not checked to increase; on load,
  NAZONES NATABROWS and the table rows may span lines, but repeat counts (`r*v`)
  and `/` are not read; fixed format; REACTION1 and VARIABLE_SOLUBILITY are still
  not written or read.
- Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_bct_b3.py`): FloPy file =
  hand-written file and sensitivity for immobile components with adsorption, decay
  and chain decay (2.8.1; unstructured grids and one-layer structured grids) and
  for IAREA_FN 4 and 5 and IKAWI_FN 3 and 4 (both engines).

### Stage 5.LISTS-DISU — CHD, DRN, GHB and RIV lists on unstructured grids

- Audited against ULSTRDU (`utl7u1.f`), UPARLSTAL, UPARLSTRP, UINSRP and UPARLSTSUB
  (`parutl7.f`) and the AR/RP routines of the four packages in USG-T 2.8.1.
- On unstructured grids the loaders of `MfUsgChd`, `MfUsgDrn`, `MfUsgGhb` and
  `MfUsgRiv` read the rows of each period with FloPy `ulstrd`, so SFAC, OPEN/CLOSE
  (with SFAC inside the file) and EXTERNAL are read again, as they were with the
  `flopy.modflow` classes these classes replaced in the USG package list. SFAC
  scales `shead` and `ehead` in CHD and `cond` in DRN, GHB and RIV.
- PARAMETER is read too: the definitions (with and without INSTANCES), SFAC and
  OPEN/CLOSE inside a definition, the activation records of each period and the
  PVAL value when the model has one. Names are read as URWORD reads them (single
  quotes, no case, the first 10 characters). The parameter rows follow the
  non-parameter rows, scaled by the parameter value; the lists are kept expanded
  and are written without PARAMETER, SFAC, OPEN/CLOSE or EXTERNAL.
- AUXILIARY is read as well as AUX in CHD, DRN and GHB, and the cell-by-cell file
  name of DRN and GHB is taken from the name file, as in RIV.
- What was loaded before is unchanged: AUX names with their case, NOPRINT,
  MERGE_BED_K1 and the RIV warning for values after the AUX values (only for the
  stress-period rows of the RIV file itself; not for the rows of a parameter
  definition, nor for rows read from an OPEN/CLOSE file or an EXTERNAL unit).
- Limit: in CHD, DRN, GHB and RIV an OPEN/CLOSE name in quotes that holds a blank
  fails on load with the `AssertionError` of `ulstrd`, which cuts the name at the
  first blank. USG-T 2.8.1 and 2.7.0 read it, and DRT, HFB, QRT and SGB read it;
  FloPy never writes that form.
- Not checked on load: the parameter type, a parameter activated twice in a
  period, NLST <= 0 and MXACT. Outside these records and still open: fixed format
  with AUX values, comments before ITMP and the BINARY option in RIV, more than
  five AUX variables in GHB.
- Found in the shared FloPy code and not changed here: `Package.load` builds the
  rows of a parameter with the structured fields on an unstructured grid
  (`pakbase.py`) and skips the first CHD option; `ModflowParBc.load` ignores SFAC
  inside a parameter definition on both grid types; `ulstrd` takes a quoted
  OPEN/CLOSE name up to the first blank. Once the first and the third are
  corrected there, the parameter reader added here can give way to `Package.load`.
- A test loads, with the class of the package list and with the `flopy.modflow`
  class, every form that class loads, on both grid types, and compares the data.
- Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_lists_disu.py`): a
  hand-written file with PARAMETER, SFAC, OPEN/CLOSE and EXTERNAL and the file
  loaded and rewritten by FloPy give the same heads and the same package term of
  the budget, and a changed SFAC changes the result.

### Stage 5.RCH-F41 — RCH concentration flags, IRCH reuse and INIRCH

- Audited against `GWF2RCH8U1AR`/`RP` (`gwf2rch8u1.f`), the recharge terms of the
  transport equation (`gwt2bndsu1.f`) and the RTS updates (`glo2basu1.f`, ATS1AJ) of
  USG-T 2.8.1.
- `MfUsgRch` takes IRCHCONC as `irchconc` (one 0/1 flag per MCOMPT component, 1 by
  default) and keeps it through load and write. Before, load read it and dropped it,
  so a file with `1 0` was rewritten as `1 1` with one concentration array more.
  Only the arrays of components with flag 1 are written; INCONC only in periods
  with data.
- The CONC option needs the component counts of a BCT package, or counts set by
  hand on a model without BCT; they are checked again before writing.
- Unstructured grids, NRCHOP=2: without CONC and RTS a period without `irch` data
  writes INIRCH -1 and no array (it wrote the node count without the array, which
  USG-T cannot read). Load keeps the INIRCH < 0 read as `inirch`, which on DISU only
  takes values < 0 (the count comes from the `irch` array). Period 1 must read
  IRCH.
- Keywords (CONC, SEEPELEV, RTS, INCONC, INSELEV, INRCHZONES) are read as whole
  words in any case, as URWORD reads them.
- Structured grids, NRCHOP=2: USG-T uses INIRCH as the number of recharge cells in
  the transport terms (`gwt2bndsu1.f` :3508, :3521; the mass budget uses the same
  count, :3586, :3599) and in the RTS updates (`glo2basu1.f` :3342, :3353). With
  INIRCH = 1 only the first cell gets the recharge concentration or the RTS
  record: the other cells take recharge without mass, and nothing in the output
  shows it. `MfUsgRch` keeps the INIRCH read in each period (`inirch`); with CONC
  or RTS a new model writes NROW*NCOL (also in the periods without `irch` data,
  below), a lower value read from a file is kept and
  `write_file` warns with the consequence, and `inirch_ncpl=True` writes NROW*NCOL
  in every period that reads IRCH. Without CONC and RTS nothing changes.
- NRCHOP=2 with CONC or RTS, structured or unstructured: a period without `irch`
  data writes the current IRCH again with its full count (NROW*NCOL, or its nodes
  on DISU), the file of the same model with `irch` for every period; it was a
  reuse, so with CONC no recharge mass was added in those periods. The IRCH is an
  INTERNAL array in each of those periods, so the file grows with the number of
  periods. A period that reuses IRCH, read from a file or given as `inirch` < 0,
  keeps it and `write_file` warns with the consequence (with CONC no recharge mass
  in that period, `gwt2bndsu1.f` :3508; with RTS the RTS records read after the
  start of the period are not applied, `glo2basu1.f` :3342, :3353);
  `inirch_ncpl=True` writes the current IRCH there. Without CONC and RTS the
  written file does not change, except that a DISU file read with INIRCH < -1
  keeps that value (it was written as -1). Backed by runs with both engines.
- Not written, with the equivalent input in the message (`NotImplementedError`,
  each backed by a run with both engines): RTS with an IRCH node above the number
  of IRCH nodes (unstructured) or below layer 1 (structured), whose zone USG-T
  looks up in IZNRCH positions it never read.
- Rejected before the file is opened (`ValueError`): IRCHCONC other than 0 or 1;
  `irchconc`/`rchconc` without CONC; a flag 1 without concentrations in period 1
  (USG-T allocates RCHCONC without initial values, `gwf2rch8u1.f` :120); no IRCH in
  period 1.
- Limits: with RTS and NRCHOP=2 USG-T takes the zone by node number, not by the
  position of the entry; a loaded file with RTS and a period that reuses RECH
  with a low INIRCH or a reused IRCH (also DISU) is not reproduced on rewrite (RECH
  is written in every period, as upstream FloPy does, and USG-T applies the RTS
  record again to every IRCH cell when it reads RECH, `gwf2rch8u1.f` :429-442; the
  warnings say so); the RTS file contents are not read; fixed format.
- Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_rch_f41.py`): FloPy file =
  hand-written file for IRCHCONC `1 0`, for IRCH that changes and that is reused,
  and for INIRCH 1 and NROW*NCOL, with the recharge mass and the RTS rates read
  from the listing.

### Stage 5.CLN-T1 — CLN transport data per component

- Audited against `SGWT2BCT1CLN` (`glo2btnu1.f` :2034-2165) of USG-T 2.8.1; there
  is one reader for structured and unstructured grids.
- `MfUsgCln` builds, writes and loads the transport block for the NTCOMP
  components: `conc` has NTCOMP entries (species, temperature with IHEAT=1,
  immobile components); `zodrw`/`fodrw` have MCOMP entries and are written only
  with IZOD/IFOD 1 or 3; `sptlrct` has, for each component, MCOMP arrays (one per
  parent position). Before, the block was written for MCOMP components, one
  SPTLRCT array per component and ZODRW/FODRW with any IZOD/IFOD, which gave files
  short of, or with more, arrays than USG-T reads.
- A flat list in `sptlrct[i]` is one array per node, as in upstream FloPy; one
  array per parent needs a list of exactly MCOMP arrays.
- `write_file` and `load` work out the layout before the file is opened;
  `write_file` raises `ValueError` if the BCT package or the model counts changed
  since the package was built.
- Guards (`NotImplementedError`, a protection, not support), each backed by a
  run with both engines: SPATIALREACT without CHAINDECAY (USG-T allocates SPTLRCT
  only with CHAINDECAY but reads it for the CLN nodes: remove SPATIALREACT) and
  IZOD/IFOD=3 with IADSORB=0 (ZODRW/FODRW are not allocated: use 1).
- Limits: with BAS DPIN, USG-T reads the CLN CONC values and does not use them
  (:2152-2157); a sequence longer than the components is accepted and the extra
  entries are not written, as before.
- Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_cln_transport.py`).

### Stage 5.BCT-B2 — BCT CHAINDECAY, SPATIALREACT, MULTIFILE and REACTION1

- Audited against `SGWT2BCT1S` and `SGWT2BCT1G` (`glo2btnu1.f`) of USG-T 2.8.1.
- CHAINDECAY: NPARENT per species, then NPARENT values of JPARENT and of STOTIO.
  `nparent` is required; JPARENT and STOTIO were built with MCOMP values whatever
  NPARENT was. With SPATIALREACT, one SPTLRCT array per layer for each parent
  replaces STOTIO (`sptlrct`); it was not written at all.
- The chain data are checked when the package is built, before the model is
  changed, and again by `write_file` before the file is opened.
- Unstructured grids run with local USG-T 2.8.1 and 2.7.0 builds
  (`test_usgt_bct_b2.py`): FloPy file = hand-written file, sensitivity to each
  STOTIO coefficient, uniform SPTLRCT = STOTIO.
- Structured grids are read and written only. USG-T 2.8.1 reads JPARENT into
  ITEMP after deallocating it (:912-923, :1165); compiled with gfortran, 2.8.1 and
  2.7.0 stop with a segmentation fault while reading the file, so `write_file`
  warns for a structured grid with parents. Line 1176 gives every STOTIO
  coefficient of a species the last value read; this is read in the source and
  not observed.
- MULTIFILE: no code change; a reading/writing test and an engine test (the root
  name is read in upper case).
- REACTION1 raises `NotImplementedError` when the package is built and on load:
  USG-T 2.8.1 reads a reaction block from the BCT file that `MfUsgBct` does not
  write or read. USG-T 2.7.0 ignores the option.
- Limits: parents are checked in 1..MCOMP (USG-T accepts up to NTCOMP); IMCOMP with
  per-species data stays guarded.

### Stage 5.MDT-FIXED — MDT header in fixed format

- Audited against `GWT2MDTU1AR` (`gwt2mdtu1.for` :76-127) of USG-T 2.8.1: with
  IFREFM=0 the header is `READ(IN,'(I10)') IMDTCB, IMDTCF`, so IMDTCF is the I10
  field of the next record, comments are not skipped and the options are searched
  in a line that this branch never reads.
- `MfUsgMdt` writes and loads the two I10 records without a heading in
  fixed-format models. A blank field is 0 and blanks inside a field are ignored,
  as USG-T 2.8.1 and 2.7.0 compiled with gfortran read it; other text raises
  `ValueError`. Free format is unchanged.
- The header options (FRAHK, FRADARCY, TSHIFTMD, SEPARATE_AI2, MULTIFILE_MD) raise
  `ValueError` in a fixed-format model, when the package is built and before the
  file is opened: USG-T ignores them there without a message.
- Limits: the format is taken from the model, so `MfUsg.load` must read BAS6
  before MDT; with IDPF!=0 the fixed format is checked by reading and writing only;
  the failure of a free-format header in a fixed-format model is a gfortran
  runtime error, not observed with the official Windows executable.
- Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_mdt_fixed.py`): FloPy
  file = hand-written file = free-format run, plus sensitivity.

### Stage 5.SMOKE — model check with HFB, STR on the base class, free_format_npl on load

- Four items that made the smoke-test job fail. Three of the failing tests are
  upstream tests (`autotest/test_usg.py`), which were not modified.
- **HFB.** `MfUsg.load` runs `model.check()`, and `Package.check` read the plain
  dict that `MfUsgHfb` keeps in `stress_period_data` as an MfList, so loading any
  model with HFB failed with `AttributeError`. `MfUsgHfb.has_stress_period_data`
  is now False and `check()` takes the same path as `ModflowHfb`: there is no
  HFB-specific check. The attribute, the constructor, `load` and `write_file` are
  unchanged. Not fixed here: `MfUsgDrt`, `MfUsgQrt` and `MfUsgTib` also keep a
  dict there, so `check()` still fails for them.
- **STR.** `MfUsg` registers the base `ModflowStr` again, as upstream, and the
  guarded `MfUsgStr` of Stage 4.6A was removed: the name `flopy.mfusg.MfUsgStr`
  no longer exists. `ModflowStr` handles the node-based reach list of an
  unstructured grid; with free format it is the record USG-T reads
  (`gwf2str7u1.f:916-925`, same file in 2.8.1 and 2.7.0). SUB and SWT keep their
  guards. Known limitation, an upstream defect that is not fixed here: with fixed
  format on an unstructured grid `ModflowStr` uses `3I5,F15.0,4F10.0` for the
  reach records and the engine reads `3I10,5F10.0` (`gwf2str7u1.f:912-915`, `:927`).
- **free_format_npl.** `MfUsg.load` no longer forces `free_format_npl = 10` for
  DISU models; it stays unset unless the user sets it, as upstream. Behaviour
  change: a loaded DISU model is now rewritten with every `(FREE)` array record
  on one line. The DISU connection arrays take NJA values on one line (2 099 760
  characters in the `Conduit_Nest` example). Set `m.free_format_npl = 10` after
  loading to wrap them; the DISU `top` and `bot` arrays use a Fortran format and
  keep one layer per line either way. USG-T reads `(FREE)` arrays with
  list-directed input (`utl7u1.f:754-755` and the other array readers).
- **SMS SHIFT test.** `test_usgt_exe_sms_shift_is_read` required the run with
  SHIFT to end with dry cells. How that run ends depends on the engine build, so
  the test now accepts normal termination with dry cells, or no convergence in
  the first time step with the 100 outer iterations of MXITER used up
  (`glo2sms-u1.f:947-956`, `:1153-1154`). It still requires the SHIFT echo, outer
  iterations that differ from the control, and a control that terminates without
  dry cells. A passing test does not tell which of the two ends a build gave.
- Run with local USG-T 2.8.1 and 2.7.0 builds: three DISU examples written with
  and without wrapping give identical heads and concentrations
  (`test_usgt_free_format_npl.py`), and a one-off run outside the test suite read
  a line of 24 315 000 characters (NJA = 1 621 000) with both builds. With the
  executables that CI installs, these tests pass on Linux, macOS and Windows;
  lines longer than 2 099 760 characters were not run with them.
- Not changed here: fixed-format STR on unstructured grids, the SUB and SWT
  guards, `check()` for DRT, QRT and TIB.

### Stage 5.OC-B1 — OC solver words per period, REAL text and COMPACT BUDGET without AUX

- Audited against `SGWF2BAS7J`/`SGWF2BAS7N` (`glo2basu1.f`) of USG-T 2.8.1 and
  2.7.0. Word-format OC has one reader for structured and unstructured grids.
- `MfUsgOc.load` keeps the per-period solver words that USG-T 2.8.1 reads besides
  MXITER: HCLOSE, BTOL, THETA, AKAPPA, GAMMA, AMOMENTUM, NUMTRACK, BREDUC, RESLIM
  and TRUNCATEDNEWTONCUTOFF, with the text of their value; `write_file` writes them
  back and `check()` knows them. Before, the last eight were dropped without a
  message and HCLOSE/BTOL were rewritten with four decimals.
- USG-T 2.7.0 reads HCLOSE, BTOL and MXITER only and stops at the other eight
  words. FloPy does not know the engine version, so it writes what the package holds.
- `COMPACT BUDGET` without `AUX` is kept on load and rewrite (`compact_aux`, a
  keyword argument, True by default). The constructor signature and the default
  output (`COMPACT BUDGET AUX`) are unchanged. Ten example models are now rewritten
  without `AUX`, as their files have it.
- Behaviour changes on load (`ValueError` instead of a silent loss): a solver word
  before the first `PERIOD` record (USG-T stops there); a record whose first word
  matches none of the words FloPy handles, including a record that starts with an
  integer; a solver word without a value or with a value that is not an explicit
  finite REAL or INTEGER (a FloPy guard: USG-T reads some of them, e.g. a missing
  value as 0). The same values are rejected by `write_file` before the file is opened.
- Known limit: the older branches match the first word by substring, so words
  such as `PRINTX` or `MXITERS`, at which USG-T stops, are still accepted.
- Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_oc_solver.py`): the
  FloPy rewrite gives the same listing echo, heads and budgets as the hand-written
  file; HCLOSE/BTOL keep their value; `COMPACT BUDGET` without `AUX` gives no
  auxiliary column in the GHB budget records. The WEL package of USG-T 2.8.1 saves
  its auxiliary values with or without `AUX`.
- Not changed here: numeric OC, FASTFORWARD/FASTFORWARDC, BOOTSTRAPPING, MXITER
  parsing, header records after a PERIOD record, comments after the first record.

### Stage 5.BCT-B1 — BCT header and read conditions

- `MfUsgBct.load` reads the record MBEGWUNF MBEGWUNT MBECLNUNF MBECLNUNT with any
  IFMBC≠0, as USG-T does and as `write_file` already wrote it (it was read only
  with IFMBC=1).
- The zero-order and first-order decay arrays follow the USG-T 2.8.1 readers
  (`SGWT2BCT1S` and `SGWT2BCT1G`, the same in 2.7.0): IZOD=1 ZODRW; IZOD=2 ZODRS
  and IZOD=3 ZODRW and ZODRS, both only with IADSORB>0; IZOD=4 ZODRW, ZODRS and
  ZODRAW only with A-W_ADSORB (also with IADSORB=0); IFOD likewise. Before, ZODRW
  was written with IZOD=3 without adsorption and with IZOD=4 without A-W_ADSORB,
  and ZODRS was missing with IZOD=4, A-W_ADSORB and IADSORB=0. An array that USG-T
  does not read is no longer required and, if passed, is neither kept as an
  attribute nor written (behaviour change).
- `solubility=True` writes the SOLUBILITY option and `sollim`/`solslope` (one value
  per mobile component) once, after the A-W arrays and before the per-species
  arrays; `load` reads them there. Before, the arrays were never written and were
  read inside the species loop.
- Guards (`NotImplementedError`, not support): VARIABLE_SOLUBILITY on load and on
  construction (`variable_solubility` or `solubility=2`, which used to become
  SOLUBILITY silently); IHEAT=1 with IADSORB=0 on a structured grid on load and on
  write, because the structured reader reads BULKD only with IADSORB but uses it
  for the heat capacity term. DISU is unchanged.
- `write_file` raises `ValueError`, before the file is opened, when `izod`, `ifod`,
  `iadsorb`, `aw_adsorb` or `solubility` were changed after construction and the
  arrays they need were not built.
- Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_bct_b1.py`): SOLUBILITY
  and IZOD=4 with and without A-W_ADSORB give the same CON file as hand-written
  files, with sensitivity controls.
- Not changed here: CHAINDECAY, SPATIALREACT, the A-W_ADSORB branches, REACTION1,
  fixed format, CLN decay conditions, the MBE unit numbers on a direct load, the
  caller's handle closed by `load`. IZOD/IFOD=3 without IADSORB is written as USG-T
  reads it, but the engine then uses an unallocated array.

### Stage 5.NTCOMP-B3 — MDT per-species arrays by NTCOMP

- Audited against `gwt2mdtu1.for` (GWT2MDTU1AR) of USG-T 2.8.1; the 2.7.0 reader
  is the same. MDT has one reader for structured and unstructured grids.
- `kdmd`, `decaymd`, `yieldmd`, `diffmd` (and `aiold1md`, `aiold2md` with TSHIFTMD
  > 1e-10) have one value per component: the MCOMP mobile species, then the
  temperature when IHEAT is 1 (a scalar is used for all). FloPy used `model.mcomp`,
  so with heat it wrote one block less and USG-T stopped reading the arrays of the
  last component.
- Immobile components (IMCOMP > 0) raise `NotImplementedError` when building,
  loading and writing: USG-T reads the arrays for NTCOMP components into arrays
  sized for MCOMPT (`gwt2mdtu1.for:169, 251`). This is a protection, not support.
- The counts come from the model transport context. A removed or unsynchronized
  BCT raises `ValueError`; without BCT and with `itrnsp` 0 the model counts are
  used as they are. `write_file` checks the counts and the array lists before the
  file is opened.
- `load` does not close a file handle passed by the caller.
- Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_mdt.py`, DISU model,
  IHEAT=1): FloPy-written and hand-written MDT files give the same CON and HDS
  files; the DIFFMD of the temperature changes the temperature and not the solute;
  a file with the MCOMP blocks only does not run.
- Not changed here: SEPARATE_AI2/MULTIFILE_MD outputs, fixed format, the IDPF≠0
  branch (`gwt2mdtu1.for:209`), immobile components.

### Stage 5.RCH-B2 (partial) — RCH INRCHZONES and INSELEV per stress period

- Audited against `gwf2rch8u1.f` (RP) and `glo2basu1.f` (RTS records) of
  USG-T 2.8.1; the RP logic is the same in 2.7.0. INRCHZONES n > 0 reads
  IZNRCH and sets the number of RTS zones to n; 0, a negative value or no
  keyword reuses the zones. INSELEV n > 0 reads SELEV and turns seepage on;
  0 or no keyword turns it off for the period; a negative value keeps the
  previous state (a -1 after a 0 does not turn it on again).
- `MfUsgRch` wrote `INRCHZONES 1` and `INSELEV 1` with an array in every
  period (F42): a model with two RTS zones lost the second one, and a 0 or
  missing INSELEV turned seepage back on. Load read an array for any value
  other than 0, so INSELEV -1 failed. Now the new arguments `inselev` and
  `iniznrch` (dict `{kper: int}` or one int per period, after `filenames`,
  so the positional order is unchanged) keep the values; load keeps the
  values it reads (no INSELEV keyword is kept as 0) and only the arrays it
  reads (`rch.selev[kper]` still returns the array in use). The period 1
  INRCHZONES is the number of RTS zones; it may differ from the RTS header
  count, which USG-T does not use then, and both are kept. Without values,
  a period with an array writes INRCHZONES with that number (`mxrtzones`
  in period 1) / `INSELEV 1` and any other period writes no INRCHZONES /
  `INSELEV -1`.
- `ValueError` before the package is added to the model, and again in
  `write_file` before any output (attributes may change): `iznrch` or
  `iniznrch` without RTS (F43), `selev` or `inselev` without SEEPELEV, RTS
  without zones in period 1 (USG-T allocates the RTS array there; without
  it the run stops with a negative time step), a later positive
  INRCHZONES other than the period 1 one (USG-T keeps the period 1 array
  size and reads the new number of values from the RTS file without a
  check), an array in a period whose value does not read it or the other
  way round, arrays whose shape differs from RECH, `selev`/`iznrch` keys
  that are not integer stress periods (float, bool or text keys, which
  `Transient2d` would convert, e.g. 0.9 to 0), periods out of range and
  non-integer values. A `Transient2d` given as `selev`/`iznrch` is not
  changed (it was rebuilt in place, also when the package was rejected).
  The file is built in memory and opened at the end; a file handle passed
  as `f` is no longer closed. Array file entries (e.g. external files) are
  made after the checks, so an error there can still leave them. A key set
  with `rch.selev[0.9] = ...` is converted by `Transient2d` before FloPy
  sees it.
- Two existing tests built files USG-T cannot run and were changed: the RTS
  header test now gives zones for period 1, and the #2763 repro test now
  sets `mxrtzones=2` for its `iznrch` array.
- Run with USG-T 2.8.1 and 2.7.0 (local builds): two RTS zones in three
  periods (other zones in period 2, reused in period 3), a header count of
  1 with INRCHZONES 2, INRCHZONES -1/0, INSELEV 1/0/-1/1, seepage off in period 1 and on later, RTS and SEEPELEV
  together: the rewritten and the from-scratch files give the heads and
  recharge budget of the hand-written controls.
- RCH stays Partial. Still open: per-component IRCHCONC flags (F41), INCONC
  given once and DISU with NRCHOP=2 and IRCH given once. Load still writes
  RECH again in every period (same values). See `USGT_roadmap.md` (RCH and
  RTS rows).

### Stage 5.DDF-B1 — DDF sharp interface without CLN, precision and validation

- Audited against `density.f` (DDF1AR, SHARPINT1AR) and `utl7u1.f` (URWORD,
  URDCOM) of USG-T 2.8.1; both files are the same in 2.7.0.
- With ISHARP other than 0, the record HSEA ISWIUN is written after the
  NONLINEAR table and read back (`hsea`, `iswiun`; ISWIUN missing on load is
  0). FloPy did not write it, and USG-T stopped at end of file in the DDF
  unit (the next package is not read). `hsea` is required with ISHARP and
  rejected without it, as is an ISWIUN greater than 0. The new arguments
  follow `filenames`, so the existing positional order is unchanged.
- ISWIUN greater than 0 registers a binary output file (extension `zta`,
  `filenames=[DDF file, interface file]`), saved by USG-T with the OC head
  flags and readable with `HeadUFile(text="interface elev.")`. The name and
  unit are kept by `MfUsg.load` (also when the DATA(BINARY) entry is listed
  before DDF in the name file) and `change_model_ws`. The constructor
  computes the name `add_output_file` would register (the base name of the
  given path, or the default name and its fallback) and raises `ValueError`,
  without changing the model, when the unit is a package unit, an external
  file or an output of another package (or of none), when that name is
  already an output, an external file or a package file of the model, or
  the DDF file itself, and
  when an output is still registered for DDF on another unit (replacing a
  DDF package with another ISWIUN is refused until that output is removed
  with `model.remove_output`). On load the ISWIUN entry of the name file
  must be DATA(BINARY). `write_file` raises `ValueError` before opening the
  file if `iswiun` was changed, or if its output was removed, renamed, made
  non-binary or given to another package. These are the cases tested; other
  ways of editing the model's file lists are not checked.
- The header and the table are written without rounding (they were written
  with 2 decimals and 6 significant digits; CSTD 0.0357 became 0.04, which
  changes heads). USG-T reads the header into a single-precision variable,
  so its effective precision stays single; the table is read in double
  precision.
- Load reads the subset of USG-T input described here, not every form
  that the list-directed READ of the table accepts: `#` comments in column
  1, blank, comma or tab separators, D exponents, integers missing at the
  end of the first record are 0, NONLINEAR only as the item after ISHARP
  (in ISHARP's place it raises `ValueError`), and table rows that continue
  on later lines (the rest of the last line is ignored). Null values, `/`,
  repeat counts, quotes, blank records and end of file raise `ValueError`
  instead of being read as zeros. `load(f)` closes only the files it opens,
  also after an error, and leaves a given file object after the last
  record read.
- Input is checked in the constructor, before the package touches the
  model, and again in `write_file`, before the file is opened: finite real
  densities, CSTD and HSEA; integer flags (fractions are not truncated);
  ISWIUN an integer 0 or greater; RHOFRESH not 0; CSTD not 0 when ISHARP is
  0, also with NONLINEAR (USG-T divides by CSTD before using the table);
  RHOSTD different from RHOFRESH with ISHARP (USG-T divides by their
  difference); a non-empty table only with NONLINEAR, two values per row,
  strictly increasing concentrations (one row is accepted). USG-T reads
  RHOFRESH, RHOSTD, CSTD and HSEA into single-precision (REAL) variables,
  so these zero denominators and the REAL range (overflow, and underflow to
  0 of a denominator) are checked on the single-precision values, for
  example RHOSTD = 1000 + 1e-7 with RHOFRESH = 1000 and ISHARP; the values
  are still written as given. These are protections; those cases were not
  run with USG-T.
- Not supported (`NotImplementedError`, no file written): BAS without FREE
  (USG-T reads the first record with 5F10.4 and stops on its integers),
  also on load when the BAS package is already in the model (before the
  file is opened or the model changes; without a BAS package the format is
  not inferred), and
  ISHARP with CLN, when writing (CLN package or a CLN entry kept in the name
  file) and when loading (CLN in the model or in the name file, also with
  `load_only`). USG-T then reads ZETASWI for the CLN nodes, and its CLN
  branch of ZETANODE uses an unset index. Non-sharp DDF with CLN is
  unchanged.
- `check()` reports an error for ISHARP 0 without a BCT package (USG-T
  stopped with a segmentation fault). With a structured grid, non-sharp DDF
  and saved heads also stopped USG-T 2.8.1 and 2.7.0 with a segmentation
  fault; this is not checked.
- Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_ddf.py`, DISU
  model with LAYTYP 4): FloPy-written and hand-written files give the same
  heads and interface elevations (ISHARP 1 and 2, sharp after a table, CSTD
  0.0357, NONLINEAR equivalent to the linear header); HSEA changes the
  heads; the interface elevation agrees with the analytical value; hand
  files with commas, D exponents and continued rows are read by FloPy as
  by USG-T; a model loaded from its name file and written again gives the
  same heads and interface elevations. The sharp interface was not run on
  a structured grid or with CLN.
- Not changed here: BCT, CLN, OC, the structured interface output, IEQSWI.

### Stage 5.DPT-B1 — DPT read sequence, components and DPF

- Audited against `gwt2dptu1.f` (GWT2DPTU1AR) of USG-T 2.8.1, with 2.7.0 as
  the compatibility version.
- With a DPF package, PHIF and the FRAHK, MOBILESAT and INPUTSAT options
  are not written or read (USG-T reads them only when the flow is not dual
  porosity); DLIM is written with DPF and IDISPIM not 0. FloPy wrote PHIF
  with DPF, and USG-T then read every later array shifted without an error.
  When writing, dual porosity is the presence of a registered DPF package;
  `model.idpf` must agree with it (`ValueError` otherwise, for example after
  the DPF package was removed, since `model.idpf` is not reset). When
  loading, `model.idpf` from the name file is used, so DPT loads without
  the DPF object (`load_only`). A replaced DPF package is accepted. The
  single-domain options with DPF raise `ValueError`.
- `concim` has one value per component, the MCOMP mobile components then
  the IMCOMP immobile components (a scalar is used for all), and is written
  and loaded for all of them. Immobile components are supported only
  without adsorption, decay and A-W_ADSORBIM, the input that USG-T 2.8.1 and
  2.7.0 read the same way (2.8.1 also reads reaction arrays for immobile
  components; 2.7.0 does not).
- Load: the option words are compared in upper case and the last of
  MOBILESAT and INPUTSAT sets the saturation option, as in USG-T. Building a
  package with both `mobilesat` and `inputsat` True raises `ValueError`.
- The default unit number 158 is registered (it was `None`, and writing the
  name file failed). `write_file(f)` writes into the given file object and
  does not close it; `load(f)` does not close a given file object and
  closes the files it opens, also after an error.
- The component counts are taken when the package is built (it needs a BCT
  package, or counts set by hand); `write_file` raises `ValueError` if the
  BCT package was removed, replaced by one with other counts, or its counts
  changed. `write_file` also checks the package as it is when written,
  not only as it was built: the unsupported options below, the current BCT
  package (CHAINDECAY with SPATIALREACT), MOBILESAT with INPUTSAT, the
  A-W_ADSORBIM indices, and that every array the current flags and counts
  read is present (`ValueError` naming the missing array, for example
  `bulkdim` after setting `iadsorbim` on a package built without
  adsorption). Supported changes (header values, options, arrays assigned
  to an existing attribute, flags that need no new array) are written. The
  whole text is built before the file is opened, so a rejected package
  leaves the file or the file object untouched.
- `htcondsim` is deprecated and never written (USG-T reads one heat array in
  DPT); a value other than 0.0 emits `DeprecationWarning`.
- Not supported yet (`NotImplementedError` before any array is written or
  read; limits of this class, not invalid USG-T input): IHEAT=1, the
  SD_MASS_TR option, immobile components with reactions or A-W_ADSORBIM,
  BCT CHAINDECAY with SPATIALREACT (SPTLRCTIM), IZODIM/IFODIM 3 without
  adsorption and 4. INPUTSAT is written as before but is not claimed as
  runnable: the local 2.8.1 and 2.7.0 builds stopped with SIGSEGV in the
  case tried, as they did for the heat and IZODIM=3 cases tried.
- Run with local USG-T 2.8.1 and 2.7.0 builds (`test_usgt_dpt.py`, DISU
  model): FloPy-written and hand-written DPT files give the same CON/CIM
  files with and without DPF and with an immobile component; DDTR and the
  mobile CONCIM change the results; the immobile CONCIM does not change the
  mobile results (2.7.0 does not save immobile components in the CIM file,
  so only 2.8.1 checks their values).
- Not changed here: DPF, BCT, MDT, CLN; DPT heat, SD_MASS_TR, ZODRAWIM and
  FODRAWIM, SPTLRCTIM, immobile reactions, the fixed-format option columns.

### Stage 5.NTCOMP-B2 — EVT ETFACTOR and ETS ESFACTOR by MCOMPT

- USG-T 2.8.1 and 2.7.0 (same `gwf2evt8u1.f`/`gwf2ets8u1.f`) read the
  transport items of EVT and ETS only when BCT is in the name file, and
  then MCOMPT factors: the mobile components and temperature (IHEAT=1), not
  the immobile components. FloPy wrote and read MCOMP factors, wrote short
  records with heat and truncated them on load.
- The transport header (IETFACTOR, IESFACTOR) is written when a BCT package
  is registered, also with ITRNSP=0; without BCT, EVT dataset 2 has two
  integers and ETS item 2a four (the fifth ETS integer that FloPy wrote
  without BCT is not read by USG-T; this changes the bytes of such files).
- A scalar factor is used for every component; a list or array needs
  exactly MCOMPT values. EVT: IETFACTOR 0 means 0.0, a negative value 1.0,
  a positive value reads ETFACTOR. ETS: any IESFACTOR other than 0 reads
  ESFACTOR, so `esfactor=None` with IESFACTOR≠0 and transport raises
  `ValueError` (FloPy wrote ones before). Loading a negative IETFACTOR keeps
  1.0 (not an array).
- Consumer packages can be built before BCT. The factors are checked when the
  counts are known and again before the file is opened or a handle is
  written. With an active factor, `ValueError` is raised when the BCT package
  was removed, was added without its constructor (counts not set by it) or
  its counts changed after construction. An inactive factor writes the
  flow-only header after BCT is removed. If no BCT was ever added and
  `model.itrnsp` is not 0, the counts assigned by hand are used
  (manual-count mode, to write a package file on its own; such a model is
  not runnable without BCT).
- Load: free-format factors are read as a subset of READ(IN,*) (several
  records; blanks or one comma with optional blanks as separator, an end of
  record counting as a blank, so a final comma continues on the next record;
  `r*c` repeats; the rest of the last record is skipped once MCOMPT values
  are read). Not supported, with `ValueError`: null values (a comma before
  the first value, two commas with only blanks or ends of record between
  them, `r*` without a constant), which Fortran accepts and which would
  leave a factor undefined or shift the components, and the slash
  terminator; end of file or an invalid token also raise `ValueError`. A
  short record followed by a record of numbers is read as a continuation,
  as in Fortran, and cannot be detected. Fixed format reads 20F10.3 records
  (implied decimals, blank fields 0) and the item 2a/dataset 2 integers by
  columns. Written free-format values are always separated by a blank (an
  ESFACTOR of 100 or more was joined to the previous value); EVT keeps
  3 significant digits (10.2e) and ETS 6 decimals. In fixed format a value
  that does not fit 10 columns is written as 10.3e; a finite ESFACTOR that
  still does not fit (e.g. -1e308) raises `ValueError`. The factor text is
  built before the file is opened; this is not a general guarantee that the
  ETS/EVT writers never leave a partial file.
- Run with USG-T 2.8.1 and 2.7.0 (`test_usgt_exe_transport_factor_*`): DISU
  model with heat, FloPy-written and hand-written factors give the same
  results; changing only the temperature factor changes only the
  temperature (no DDF/TVM coupling); a record with MCOMP factors does not
  run; IMCOMP without heat reads one factor. USG-T 2.8.1 stopped with
  SIGSEGV for IHEAT=1, MCOMP>=1 and IDISP=0 in that small model; the tests
  use IDISP=1 with DL=DT=0.
- Not changed here: MDT, CLN, DPT, RCH; BCT per-species options; EVT/ETS
  precision; EVT ETS zonal mode.

### Stage 5.NTCOMP-B1 — component counts and BCT immobile components

- `MfUsg` has `imcomp` (0 without BCT) and the read-only properties
  `mcompt` = `mcomp` + 1 with `iheat` = 1, and `ntcomp` = `mcompt` +
  `imcomp`, as in USG-T `GWT2BCT1AR`. `MfUsgBct` sets `itrnsp`, `mcomp`,
  `iheat` and `imcomp` on the model only when it is added to the model, after
  its checks (before, a failed construction could leave the counts changed,
  and `add_package=False` also changed them).
- `MfUsgBct` builds and loads `imconc` with IMCOMP components (it used MCOMP:
  IMCOMP > MCOMP failed while writing, and the components after MCOMP were
  lost). A scalar `imconc` is used for every immobile component; a list of
  another length, a missing `imconc` or a negative count raise `ValueError`.
- Protection, not support: IMCOMP > 0 with CHAINDECAY, A-W_ADSORB, IADSORB,
  IZOD or IFOD, whose per-species data USG-T 2.8.1 also reads for immobile
  components, raises `NotImplementedError` on construction, load (before
  any array is read; before, an immobile ADSORB array was loaded as
  IMCONC) and write. IMCOMP > 0 in fixed format raises `NotImplementedError`
  too: USG-T adds IMCOMP to NTCOMP only in the free-format branch.
  `MfUsg.load` reads BCT before BAS6, so this case is detected when the BCT
  file is written.
- `write_file` checks the counts and the per-component arrays again before
  opening the file or writing to a given handle, so a rejected write keeps an
  existing file. The counts cannot change after construction: `mcomp`,
  `iheat` or `imcomp` different from the values the arrays were built with
  (also when the model counts are changed the same way, for example `iheat`
  0 to 1 or 1 to 0), or package and model counts that differ, raise
  `ValueError`. Build or load a new BCT instead; array values can still be
  changed. This covers this count contract only; the writer is not atomic
  in general.
- With `add_package=False` the model counts are not changed (intentional
  change). Removing BCT from the model does not reset the model counts; this
  has to be handled before the NTCOMP/MCOMPT consumers use them.
- Source audited: USG-T 2.8.1 (`glo2btnu1.f`). Run with USG-T 2.8.1 and
  2.7.0: a DISU model with MCOMP=1, IMCOMP=2 and no per-species options
  gives the initial concentrations of the three components, the same as a
  hand-written BCT file; a file with one IMCONC record fails.
- Still open: per-species data of immobile components (2.8.1 reads them,
  2.7.0 reads only the concentration), structured BULKD with IHEAT=1 and
  IADSORB=0, CHAINDECAY/SPATIALREACT records, SOLUBILITY items, ZODRW/FODRW
  written for IZOD/IFOD 3 or 4 without IADSORB/A-W_ADSORB, and the
  NTCOMP/MCOMPT consumers (MDT, CLN, DPT; ETS/EVT in Stage 5.NTCOMP-B2)
  and the RCH/BCT construction order.

### Stage 5.VORONOI — DISU arrays for extruded Voronoi grids

- `flopy.utils.voronoi.get_disu5_gridprops(verts, iverts, xcyc, top, botm)` and
  `VoronoiGrid.get_disu5_gridprops(top, botm)` return the `MfUsgDisU` keyword
  arguments (IVSD=0, IDSYMRD=0, zero-based `ja`) for a 2D Voronoi grid
  extruded into contiguous layers with the same plan view, for LPF flow. The
  function needs numpy only; building a `VoronoiGrid` still needs scipy.
- `VoronoiGrid.get_gridprops_unstructuredgrid(top=None, botm=None)`: without
  arguments the output is unchanged; with both it returns layered
  `UnstructuredGrid` properties; with only one of them it raises.
- Rejected: fractional or invalid indices, self-intersecting, duplicated or
  overlapping cells, non-orthogonal faces, non-positive thickness, holes and
  separate regions. Collinear segments of one face are summed.
- Source audited: USG-T 2.8.1 (DISU reading, FILLGFU, LPF conductances).
  Run with USG-T 2.8.1 and 2.7.0: linear flow, a vertical series and two
  layers against an independent solution, and the 7,062-node Voronoi USG
  example (same input files and heads as the hand-built arrays). Not run
  with 2.6.2.
- Not supported: holes, separate regions, pinch-outs or different plan views
  per layer, LAYCBD, CLN/GNC, anisotropy angles (CHANI other than 1),
  IDSYMRD=1, DISU6. Transport was not validated. Cell centers must be the
  Voronoi generators; gaps along the outer boundary are not detected.
  `MfUsgDisU` converts the `ja` it receives in place (pass a copy). See
  `USGT_roadmap.md` (Gap §14).

### Stage 5.G01 (partial) — RCH SELEV/IZNRCH arrays and RTS zone count

- `MfUsgRch` now stores the `selev` and `iznrch` arrays it is given (they
  were filled with `rech`) and writes the `RTS` zone count of item 2 as an
  integer (the format string raised an error, F39/F40). Same change as
  modflowpy/flopy#2770.
- Source audited: USG-T 2.8.1 (`gwf2rch8u1.f`). Run with USG-T 2.8.1 and
  2.7.0: a SEEPELEV model and a model with one RTS zone, each compared with
  a hand-written control (load and write, and from-scratch construction).
- The RTS time-series file itself stays an opaque name-file entry (Stage
  5.G03); FloPy does not read its contents. Rewriting RCH with more than one
  RTS zone still writes `INRCHZONES 1` (F42), so multi-zone RTS models are
  not rewritten correctly.
- Still open (G01): per-component IRCHCONC flags (F41), INRCHZONES/INSELEV
  flags fixed at 1 (F42), IZNRCH written without RTS (F43), loading with
  INSELEV -1/0, DISU with NRCHOP=2 and INCONC given once. See
  `USGT_roadmap.md` (RCH and RTS rows).

### Stage 5.G05 — OC with ATS: NPTIMES/TIMOT and numeric ATS records

- `MfUsgOc` reads TIMOT as USG-T does (decimals, exponents, several lines,
  commas) and writes it once after the first line with its DOUBLE value;
  ATS parameters keep their REAL text (blanks, tabs or commas between name
  and value); NPTIMES/NPSTPS turn ATS on.
- With ATS: `PERIOD k [DDREFERENCE]` without STEP; repeated or unordered
  periods and DDREFERENCE after STEP are rejected; settings are checked
  before the file is opened.
- Numeric ATS records are written as words with the values USG-T uses, or
  rejected when the word form cannot represent them (see Gap §13).
- Checked with hand-written models against USG-T 2.8.1 and 2.7.0 (rewrite =
  control). The constructor is unchanged. See `USGT_roadmap.md` (OC row,
  Gap §13).

### Stage 5.G04 — SMS options, NUMTRACK records and REAL values

- `MfUsgSms.load` keeps SHIFT (it used to be written as DAMPBOT) and the other
  record 1b options in any case and order, with or without a preset; reads
  item 2 with five values when NUMTRACK <= 0; accepts D/Q exponents.
- REALs are written with 9.2e when that keeps the REAL USG-T reads, otherwise
  with the shortest text that does; invalid REALs are rejected before the
  file is opened. STRESSPERIODSETTINGS is rejected; SOLVEROUTPUTFILE warns
  and is not kept.
- `options2` is checked on write like on load (space, tab and comma
  separators; every TRUNCATEDNEWTONCUTOFF value).
- Checked with hand-written models against USG-T 2.8.1 and 2.7.0 (rewrite =
  control). The constructor is unchanged. See `USGT_roadmap.md` (SMS row,
  Gap §12).

### Stage 5.G06 — TRTOSS stress periods in DIS/DISU

- `MfUsgDis`/`MfUsgDisU` keep `steady` and add `trtoss` (last argument):
  storage fraction per period, None/NaN = not TRTOSS; a TRTOSS period needs
  `steady=False`. Records are written as `SS`, `TR` or `TRTOSS stofrac`;
  they used to be loaded as `SS`, losing TRTOSS and its fraction.
- Load follows URWORD (case-insensitive flags, E/D/Q or letterless
  exponents, 30-character words); unknown flags, NaN/Inf and out-of-range
  fractions are rejected; a missing fraction loads as 0.0 with a warning.
  The fraction is written so that USG-T reads the same single-precision
  value.
- SS + TRTOSS without TR is rejected (construction, load, write): USG-T
  2.8.1 reads no storage arrays then, 2.7.0 reads them. Checks run again
  before the file is opened. `period_type`/`itrss` (2.8.1 rule) are
  read-only; the old `Trtoss` argument has no effect and warns when set.
- Checked with hand-written fixtures against USG-T 2.8.1 and 2.7.0 (early
  end one step after the criterion, sensitivity to the fraction, no early
  end without ATS, rewrite = control). Open: ATS not checked, LAK with every
  period TRTOSS, DPF/CLN/transport with TRTOSS. See `USGT_roadmap.md`
  (Gap §11).

### O12-A — BCT VARIABLE_SOLUBILITY and REACTION1

- VARIABLE_SOLUBILITY (ISOLUBILITY=2): `variable_solubility=True` or `solubility=2`
  with `sollimvar` and `solslopevar` (one entry per mobile species, per-layer values
  as `adsorb`), written per species after ADSORB and FLICH and before the decay
  arrays: all layers of the limit, then all layers of the slope. The attribute
  `solubility` is ISOLUBILITY (None, 1, 2). `solubility=True` with
  `variable_solubility=True` raises `ValueError`. Load: the last option word wins;
  a word after `#`, `;` or `!!` in item 1 is still read, as USG-T reads it
  (probes vs50-vs54); words end at a blank, a comma or a tab (probe vs71); a
  VARIABLE_SOLUBILITY or REACTION1 word after the column limit is not loaded
  (`UserWarning`), in free and fixed format, and a SOLUBILITY after the limit does
  not override a VARIABLE_SOLUBILITY read before it (`UserWarning`).
- Guards (`NotImplementedError`): IMCOMP > 0 and IHEAT=1 on construction, load and
  write; CLN and DPT packages on write (probes vs19, vs21-vs23, vs27c-vs28c, vs31,
  both builds).
- REACTION1: block after the item 1 records and A-W zone data, before ICBUND; IRXNCB
  NRXN as `(I10,I10)` in fixed format and with URWORD (blank, comma or tab) in free
  format. AKRXN, NPARTL and NPARTR are list-directed: blank lines skipped, the rest of
  the line ignored, D exponent read (probes rx50-rx55). `ValueError` for NRXN < 1,
  AKRXN <= 0, participants or components outside 1..NTCOMP, coefficients <= 0,
  AMWCOMP <= 0 of a participant, and a blank line before an array control record.
  `NotImplementedError` for NRXN >= 2 with a side of two or more participants
  (ENG-RXN-1). USG-T 2.7.0 stops on REACTION1: `write_file` warns.
- Item 1: VARIABLE_SOLUBILITY and REACTION1 are written before the other option
  words; with one of them, a word past the column limit raises `ValueError` before the
  file is opened. `reaction1` turned on or off, or `solubility` changed to or from 2,
  after the build raises `ValueError` before the file is opened.
- Text written without these options is unchanged (byte lock against the base
  writer).
- Limits: see the BCT row of `USGT_roadmap.md`.

### O12-B — LAK with transport

- NSSITR/SSCNCR follow the ITRSS rule of USG-T 2.8.1 on write and load
  (THETA < 0 or ITRSS <= 0); with every period TRTOSS FloPy warns that
  USG-T 2.7.0 reads THETA only. A fixed-format THETA < 0 record without
  SURFDEPTH loads.
- TRANSPORTBOUNDARY without BCT is kept with a warning. With BCT FloPy
  warns (ENG-LAK-1, undefined engine behaviour that depends on the
  executable, see the LAK row of `USGT_roadmap.md`) and writes the data
  set 3 forms USG-T reads.
- `NotImplementedError` for MCOMP + IHEAT > 1 (ENG-LAK-2) and for
  TABLEINPUT with transport in the lake (ENG-LAK-3), on construction, on
  load and before the file is opened.
- Text written without these cases is unchanged.

### O13-A — DPT decay option 4 with A-W_ADSORBIM

- IZODIM/IFODIM=4 with A-W_ADSORBIM: new last arguments `zodrawim` and
  `fodrawim` (a scalar for every component, or one entry per component);
  for each component the water, soil and air-water decay arrays are
  written and loaded whatever IADSORBIM is (`gwt2dptu1.f` :473-504,
  :554-585). The option used to raise `NotImplementedError`.
- Guard (`NotImplementedError`): IZODIM/IFODIM 2 or 3 with A-W_ADSORBIM
  (USG-T then uses ZODRAWIM/FODRAWIM, which it sets only with option 4;
  the local builds stop),
  on construction, on load and before the file is opened. Option 4 without
  A-W_ADSORBIM stays guarded. The guard messages state what the local
  gfortran builds of 2.8.1 and 2.7.0 on macOS did; Windows not measured.
- `write_file` warns with IZODIM/IFODIM=4 (the local 2.7.0 build stops).
- The docstring states the USG-T 2.8.1 defect (with option 4 the water
  rate is read and not applied) and that A-W_ADSORBIM in DPT needs
  A-W_ADSORB in BCT (not checked yet).
- Text written without option 4 is unchanged (byte lock against the base
  writer).
- Limits: see the DPT row of `USGT_roadmap.md`.

### O13-B — DDF ISHARP

- No change in behaviour: ISHARP != 0 (any value) with any CLN package
  still raises `NotImplementedError` on write and on load, before the
  density table is read.
- The guard message and the docstring state the source facts (ZETASWI
  read and not used, ICLN never assigned in ZETANODE, the global TOP set
  by a horizontal CLN node, a short angled node made horizontal) and the
  measured facts, with the causes left open where they are not isolated.
- New tests (`test_usgt_ddf_isharp.py`): the guard with hand-written files
  that hold the ZETASWI record; without CLN, ISHARP -1 and 99 run as
  ISHARP 1 and a structured grid of one layer runs, with USG-T 2.8.1 and
  2.7.0.
- Limits: see the DDF row of `USGT_roadmap.md`.

### O13-C — FHB STAIRCASE

- `MfUsgFhb` (registered for FHB in `MfUsg`): `ModflowFhb` plus
  `staircase` (bool). `staircase=True` writes STAIRCASE at the end of
  record 1; `staircase=False` writes the same bytes as the base class.
  `load` reads the keyword as URWORD does (case, quotes, comment lines,
  column limit).
- `ValueError`: `staircase` not a bool (construction and write); record 1
  so long that USG-T would not read the keyword (before the file is
  opened).
- `NotImplementedError` on write with ATS (`MfUsgOc`) and STAIRCASE when
  NFLW = 0, NBDTIM = 1 or all stress periods are steady state with
  IFHBSS = 0 (USG-T computes a negative time step), except a single
  steady-state period in a model without a BCT package.
- `test_usg_transport.py`: the registry check expects `MfUsgFhb` for FHB.
- Limits: see the FHB row of `USGT_roadmap.md`.

### O14-A — numeric OC with ATS: NPTIMES off and steady NPSTPS

- Numeric OC with ATS records now loads as words when NPSTPS differs only
  in steady-state records (the words take the NPSTPS common to the
  transient records) and when NPTIMES is off in some records and the
  words, with NPTIMES on, act the same in those periods in any case
  (`_check_nptimes_off`; the check is wider than needed). Both used to
  raise `NotImplementedError`.
- Still `NotImplementedError`: NPSTPS that changes between transient
  records, and NPTIMES off where a TIMOT can be pending or act, or within
  rounding of the limits.
- `test_usg_transport.py`: the case `npstps_varies` leaves the list of
  rejected numeric ATS files (that file now loads).
- A numeric file with NPSTPS 0 in a record (USG-T evaluates MOD(KSTP,0),
  also in a steady-state record) is run with the engine only on macOS
  arm64, where it was measured; the words FloPy writes for it are
  compared with a word control on every platform.
- Limits: see the OC row and Gap §13 of `USGT_roadmap.md`.

### O14-B — name-file entries skipped by load_only

- `write_input` writes the entries of packages skipped by `load_only` with
  their unit and path, and in a new workspace copies the files inside the
  original workspace to the same relative path (a file outside it is
  written as an absolute reference). They used to be written by basename
  and not copied.
- Errors before any file is written: missing file, different file at the
  destination, destination folder that is a file, two entries with the
  same file, name-file line longer than 299 characters.
- `ValueError` with a skipped OC and a new workspace when a name-file
  entry still leads to a file of the original model (USG-T would write
  over the original output). Ways to go on: load the OC, add an OC,
  `remove_external`, or write in the original workspace. With other
  skipped packages the same case gives a `UserWarning`.
- Existing fork tests that write such a model to a new folder now call
  `remove_external` for those entries.
- Limits: see Gap §10 of `USGT_roadmap.md`.

### Stage 5.G03 — EVS/RTS name-file entries kept

- `MfUsg.load` keeps the `EVS`/`RTS` name-file entries (ET and recharge
  time-series files read by EVT `ETS` and RCH `RTS`) with any `load_only`, and
  `write_input`/`write_name_file` write them back once, with unit, path
  (single-quoted names with spaces, as URWORD reads them) and the options
  `FLUSH`/`NO-ARCHIVE`; other options are dropped with a warning. They used to
  be dropped, and USG-T stopped when RCH/EVT read the series.
- The files are opaque: not read or rewritten. Same workspace: untouched. New
  workspace: a relative path inside the original workspace is copied with
  exclusive creation (identical destination kept, different one rejected
  before writing); an absolute or outside path stays an absolute reference,
  so the model still depends on that file.
- Rejected before writing: unit <= 0, missing file, unit or file shared with
  what the name file lists (outputs by basename) or between EVS and RTS,
  lines over 299 characters. `preserved_nam_entries` returns copies.
- Rejected on load: an EVS/RTS unit shared with another entry of the
  original name file (the unit-keyed reader would drop one entry silently).
- Checked with hand-written fixtures against USG-T 2.8.1 and 2.7.0
  (analytical rates, ATS step ends, rewrite = control). The RTS file stays
  opaque. Writing the RCH `RTS` option no longer fails since Stage 5.G01
  (F39); multi-zone RTS rewrites still write `INRCHZONES 1` (F42). Still
  open: EVT `ETS` loading, copying entries skipped by `load_only`, the `UZF`
  entry. Not a transaction. See `USGT_roadmap.md` (EVS/RTS rows, Gap §10).

### Stage 5.01 — DPF layer-by-layer material arrays

- `MfUsgDpf.write_file`/`load` now follow `GWF2DPFU1AR` (`gwf2dpf1u1.f`,
  USG-T 2.8.1, lines 111–191): `IUZONTABIM`, all `IBOUNDIM` layers, all
  `HNEWIM` layers, then per layer `PHIF`, `DDFTR`, `SC1IM`, conditional
  `SC2IM` and conditional immobile Richards arrays. The previous
  property-by-property order was mis-read by USG-T for any multi-layer model;
  such files must be regenerated.
- Conditions use the effective LAYCON (LPF `LAYTYP` mapping with `THICKSTRT`,
  BAS `RICHARDS`/`RICHARDS_HP` promotion to 5); `TABRICH`/`BUBBLEPT` are read
  from BCF or LPF; the default DPF unit now reaches the name file.
- Richards DPF runs: FloPy-written and hand-written inputs match. In the
  small LPF/Richards/DPF case with CHD cells studied with USG-T 2.8.1, the
  9–13 % printed budget residual `D = IN - OUT` coincides within 2e-4 L3/T
  with the signed IMMOBILE STORAGE `q` of the CHD cells, which the CONSTANT
  HEAD term does not include; the engine budget is left unchanged. Executable
  characterization tests were added. See `USGT_roadmap.md` (DPF, Gap §5).

### Stage 5.D7-1 — double-precision `HNEWIM` with BAS `DPIN`/`DPIO`

- `Util2d`/`Util3d`/`ArrayFormat` accept `np.float64` (default `E24.16`,
  17 significant digits); int32/float32/bool behaviour is unchanged.
  For float64 arrays `cnstnt` is kept REAL (also on assignment), `CONSTANT`
  is used only for values exact as REAL, and binary output is not
  implemented. New `Util2d.check_real_fields()` reports those write errors
  without writing.
- `Util2d.load_bin(..., header_precision="single")` keeps its default and
  reads the 52-byte double header with `"double"`; `Util2d.load` uses it for
  float64 and has `binary_multiplier` / `binary_negative_unit_only` options
  for the 1-D readers (defaults unchanged). `EXTERNAL` with a negative unit
  is binary and `FMTIN`/`IPRN` are optional (all dtypes).
- `MfUsgDpf`: `hnewim` is float64 with `DPIN`/`DPIO`; precision (of the
  container and of every layer, including layers assigned later) and record
  checks run before the DPF file is opened; non-negative-unit binary input
  is rejected; `write_file(f=handle)` no longer closes the caller's handle.
  See `USGT_roadmap.md` (Gap §5).

### Stage 5.D7-2 — binary `HNEWIM` output

- `MfUsgDpf.write_file` writes HNEWIM layers with `format.binary = True` to a
  package file read through `EXTERNAL -n` (REAL*8 with `DPIN`/`DPIO`, REAL
  otherwise; effective values, record multiplier 1.0), registered as
  `DATA(BINARY)`. Files and name-file entries of other components are never
  replaced (normalized destinations, exclusive creation, own-entry
  tracking; an own file is identified by device and inode, so a replaced
  path, a retargeted directory link or a registered hard link is not
  rewritten). Technically closed in Gate C (2026-10-07) within these
  limits: run with USG-T 2.8.1 only (2.7 not run for D7); the other DPF
  arrays keep the generic binary handling; no full atomicity. DPF is not
  Full. See `USGT_roadmap.md` (Gap §5).

### Stage 5.02-B2 — BCF header, LAYCON and conditional records

- `MfUsgBcf` write/load follow `READBCF`/`SGWF2BCFU1S`/`SGWF2BCFU1G` (USG-T
  2.8.1): LAYCON codes as single integers (free) or `40I2` (fixed);
  fixed-format item 1 with `I10,F10.3,I10,F10.3,4I10`, checked to fit before
  writing (F10.3 reals carry a decimal point in the mantissa, e.g. `-1.E+30`:
  an exponent alone keeps the three implied decimals, so `-1E+30` would be
  read as `-1E+27`; the loader applies the same rule); fixed-format files with header options rejected before the
  destination is touched; TRPY/ANGLEX/connection array by IKCFLAG (0 on
  structured grids); SF2, TRAN/HY and WETDRY by the effective LAYCON (BAS
  `RICHARDS`/`RICHARDS_HP` promotion); optional Richards arrays `alpha`,
  `beta`, `sr`, `brook`, `bp`; KV for every layer with `IKVFLAG!=0`;
  `write_file(f=handle)` repaired (the caller's handle is left open).
- Ex3 (fixed-format BCF) rewritten by FloPy previously ran with LAYCON 0 in
  layer 2; it now reproduces the original heads.
- Not covered: DISU `IDSYMRD=1`, option detection when loading fixed-format
  files, free-format header precision. See `USGT_roadmap.md` (BCF6).

### Stage 5.02-B1 — LPF conditional records

- `MfUsgLpf` write/load follow `READLPF`/`SGWF2LPFU1S`/`SGWF2LPFU1G` (USG-T
  2.8.1): Richards arrays only where the effective LAYCON is 5 (BAS
  `RICHARDS`/`RICHARDS_HP` promote convertible layers); `WETDRY` loaded for
  any `LAYWET!=0`; `VKCB`/`WETDRY` written in steady-state models; `SY` uses
  `LAYTYP` after the `THICKSTRT` reset; DISU connection array for any
  `IKCFLAG!=0`; item 7 when any `LAYWET!=0`; `write_file(f=handle)` repaired
  (the caller's handle is left open).
- Not covered: DISU `IDSYMRD=1` connection-array lengths, LPF named
  parameters. See `USGT_roadmap.md` (LPF).

### Stage 4 — programmatic authoring (in progress)

Guided by `USGT_STAGE4_MASTER_PLAN.md`. Closing authoring gaps so USG-T packages
can be built from Python/numpy without first loading an existing model.

- **Stage 4.1 — TIB semantic support (2026-05-31):** promoted `MfUsgTib` from
  `Raw/text round-trip` to **`Full (authoring)`**, reversing the Stage 3 Card 4
  "keep raw/text" decision. Audited `GWF2TIB1RP` in `glo2basu1.f` and added a
  semantic `stress_period_data` constructor plus a `parse=True` loader covering
  the full grammar: flow blocks (`NIB0` deactivate / `NIB1` activate / `NIBM1`
  prescribed-head, with `HEAD`/`AVHEAD`/bare) and transport blocks
  (`NICB0`/`NICB1`/`NICBM1`, with multi-component `CONC`/`AVCONC`/bare); `NIB0`/
  `NICB0` node lists via `U1DINT`; 3- vs 6-int header keyed to BCT presence;
  0-based internal / 1-based file. `MfUsgTib.load` still **defaults to byte-exact
  raw round-trip** (what `MfUsg.load` uses); `parse=True` returns semantic data
  and falls back to raw on `EXTERNAL`/`OPEN-CLOSE` `U1DINT` rather than writing
  partial data. Authoring validates transport-requires-BCT, `CONC` length =
  MCOMP, and 0-based nodes. Six new focused tests (from-scratch non-transport +
  transport authoring, semantic load, write/reload byte-stable, raw fallback on
  unsupported syntax, explicit authoring rejections) join the existing raw
  round-trip test, plus a USG-T 2.7 executable smoke test
  (`test_usgt_exe_tib_prescribed_head_from_scratch`) that proves a FloPy-authored
  TIB `NIBM1`+`HEAD` record actually bends the head solution when run. Focused
  suite **107 passed**, exe suite **3 passed**, combined **110 passed** under the
  USG-T 2.7 ARM binary.
  - **Review follow-up (resolved):** made the three input modes
    (`stress_period_data`/`blocks`/`raw_body`) mutually exclusive — more than one
    mode now raises `ValueError` instead of `write_file` silently preferring
    `raw_body`; and `parse=True` now raises on a premature EOF (fewer headers
    than `nper`) so `load` falls back to the raw body rather than padding the
    file with synthetic no-op stress periods. Two tests added; focused suite
    **109 passed**, combined **112 passed** under the ARM binary. TIB stays
    `Full (authoring)`.
  - **Polish (resolved):** the mode-exclusivity check counted modes with a
    truthiness test while `write_file` branched on `is not None`, so an
    explicitly-empty mode (`raw_body=""`, `stress_period_data={}`, `blocks={}`)
    could slip past validation and still steer the writer into a silent branch.
    Validation now uses explicit presence (`is not None`) to match the writer:
    a single explicitly-empty mode is valid, but mixing it with another mode
    raises. Regression cases added; focused suite **109 passed**, combined
    **112 passed** under the ARM binary.
- **Stage 4.2 — GSF semantic support (2026-05-31):** promoted `MfUsgGsf` from
  `Raw/text round-trip` to **`Full (authoring)`**. Added a semantic
  `vertices` + `node_data` constructor, a `parse=True` loader, a semantic writer,
  and `from_grid(model, grid, zverts)`, covering the GSF grid spec: header
  (`UNSTRUCTURED [GWF]`), `nnodes`/`nlay`, vertex `(x, y, z)`, and per-node
  `(node, xc, yc, zc, layer, vertices)`. Nodes/vertices/layers are 0-based in the
  Python API and 1-based in the file. GSF is **not** read by the USG-T solver
  (no Fortran reader — it is consumed by `UnstructuredGrid.from_gridspec`), so
  correctness is validated through `from_gridspec`/`to_grid` and semantic
  write/reload rather than an executable smoke test. `from_grid` requires
  per-vertex `zverts` because `UnstructuredGrid` does not retain vertex z
  (collapsed into per-cell top/botm) — it fails explicitly rather than inventing
  elevations. `MfUsgGsf.load` still **defaults to the byte-faithful raw `lines`
  round-trip** (what `MfUsg.load` uses), with raw fallback when `parse=True`
  meets an unparsable file; raw `lines` and semantic data are mutually
  exclusive. Five new tests (semantic load, from-scratch authoring, write/reload,
  invalid-ref + mixed-mode rejection, `from_grid`) join the three existing raw
  tests. Focused suite **114 passed**, exe suite **3 passed**, combined
  **117 passed** under the USG-T 2.7 ARM binary.
  - **Review follow-up (resolved):** (1) fixed an operator-precedence bug in
    `UnstructuredGrid.from_gridspec` that wrongly rejected the valid
    `UNSTRUCTURED GWF` header (now accepts exactly `UNSTRUCTURED` /
    `UNSTRUCTURED GWF`, rejects others); (2) `parse=True` now rejects trailing
    non-comment content after the node records, so such files fall back to the
    raw round-trip instead of being rewritten without the extra lines;
    (3) generalised `from_grid` to the USG-T **top/bottom doubled-vertex**
    convention (`top_zverts` + `bot_zverts`) that `from_gridspec(...,
    split_vertices=True)` reconstructs into correct top/botm — the teaching-
    notebook pattern — keeping single-surface `zverts` as an explicit legacy
    mode and auto-dropping per-cell closing-duplicate vertices; (4) added
    `from_disv_gridprops(model, disv_gridprops, top, botm, skip_degenerate=...)`
    mapping a MODFLOW 6 DISV 2D template to a single-layer GSF (closing-vertex
    removal, degenerate-cell skip + node renumbering). Hardening: header,
    unique-node-id, and `nlay >= max(layer)+1` validation in the semantic
    constructor. Five follow-up tests added; focused suite **119 passed**, exe
    **3 passed**, combined **122 passed** under the ARM binary. GSF stays
    `Full (authoring)`.
  - **Vertex-mode follow-up (resolved):** using `gridgen2gsf.f90` as a secondary
    reference for geometry generation (primary spec stays gwutil_a 2.17), added a
    `vertex_mode` option to `from_grid`/`from_disv_gridprops` emulating the two
    GRIDGEN2GSF layouts: `"shared"`/`"parsimonious"` (default — neighbouring
    cells reuse vertex ids) and `"cell"`/`"nonparsimonious"` (every cell owns
    unique top/bottom vertices, 8 per quad, never shared). Both write each node's
    top vertices then bottom vertices so `from_gridspec(split_vertices=True)`
    recovers top/botm; `"cell"` keeps the caller's polygon order within each half
    (not byte-equivalent to the gridgen quadtree `1,4,3,2 / 5,8,7,6` winding for
    non-quads). Also documented the line-2 `IZ IC` flags per spec 2.17 (both must
    be 1). One test added (`test_mfusggsf_vertex_modes`); focused suite
    **120 passed**, exe **3 passed**, combined **123 passed** under the ARM
    binary. GSF stays `Full (authoring)`.
  - **Final follow-up (resolved):** tightened the GSF semantic contract against
    spec 2.17. (1) `_parse_semantic` now reuses `_normalize_header`, so only
    `UNSTRUCTURED` / `UNSTRUCTURED GWF` parse and e.g. `UNSTRUCTURED EXTRA GWF`
    falls back to raw. (2) `IZ`/`IC` are validated: authoring defaults to
    `(1, 1)`, accepts an omitted value as the spec's assumed `1 1`, and rejects
    anything else or a bad length (e.g. `(1,1,9)`); on load, `nnode nlay` or
    `nnode nlay 1 1` parse semantically while `0 1`, `1 0`, or an odd token count
    fall back to raw. (3) node ids must be `0..nnodes-1` contiguous and ordered —
    authoring raises on a gap/duplicate/reorder, and a file whose `inode` column
    is not `1..nnode` in order falls back to raw. (4) clarified that
    `vertex_mode="cell"` is a non-shared *generalization* (caller polygon order
    within each half) and is **not** byte-equivalent to the GRIDGEN2GSF quadtree
    `1,4,3,2 / 5,8,7,6` winding; only the top/bottom-half split is guaranteed.
    Three tests added (`test_mfusggsf_parse_header_strict`,
    `test_mfusggsf_iz_ic_flags`, `test_mfusggsf_inode_validation`); focused suite
    **123 passed**, exe **3 passed**, combined **126 passed** under the ARM
    binary. GSF stays `Full (authoring)`.
- **Stage 4.3 — gridgen2gsf utility (2026-05-31):** added a clean,
  non-interactive `gridgen_to_gsf(model, source, top=, botm=, vertex_mode=, ...)`
  in a **separate** module `flopy/mfusg/gridgen2gsf.py` (exported from
  `flopy.mfusg`) — the Python equivalent of the `GRIDGEN2GSF` program without its
  interactive flow. It builds a `MfUsgGsf` from a MODFLOW 6 `disv_gridprops`
  dict, a flopy `Gridgen` object (`get_gridprops_disv()`), or an
  `UnstructuredGrid`, delegating all GSF authoring (vertex layout, validation,
  0-based/1-based ids, `to_grid`) to `MfUsgGsf`'s public API — so `MfUsgGsf` is
  **unchanged** (Stage 4.2 stays closed) and there is no duplicated geometry
  logic. Supports `vertex_mode="shared"`/`"parsimonious"` and
  `"cell"`/`"nonparsimonious"`; `top`/`botm` are the GSF top/bottom surfaces
  (default unit slab `1`/`0`, broadcast per-vertex for grid sources). Three tests
  added (DISV shared-vs-cell + `to_grid` top/botm; Gridgen-like + UnstructuredGrid
  sources; invalid mode/source/geometry + degenerate handling). Primary spec
  gwutil_a 2.17; `gridgen2gsf.f90` used only as a geometry reference. Focused
  suite **126 passed**, exe **3 passed**, combined **129 passed** under the
  USG-T 2.7 ARM binary.
  - **Review follow-up (resolved):** (1) the shared/parsimonious mode now
    **compacts** vertices for DISV/Gridgen sources — `gridgen_to_gsf` drops
    vertices not used by any surviving cell and remaps the `cell2d` ids before
    delegating (helper `_compact_shared_disv`), mirroring the GRIDGEN2GSF
    vertex-parsimonious pass; `skip_degenerate=True` also drops a degenerate
    cell's exclusive vertices, and per-vertex `top`/`botm` arrays are remapped
    (scalars unchanged); the cell mode needs no compaction. (2) the docstring no
    longer claims to be a "Python equivalent" — it is a helper *inspired by*
    GRIDGEN2GSF, and explicitly does not parse the Fortran's interactive /
    definition / quadtree files or reproduce its grid construction (refinement,
    thresholds, rotation, offsets, quadtree). (3) the utility's focal test filter
    is `-k gridgen_to_gsf`. Two tests added
    (`test_gridgen_to_gsf_parsimonious_compacts`,
    `test_gridgen_to_gsf_skip_degenerate_compacts`); `MfUsgGsf` unchanged.
    `-k gridgen_to_gsf` **5 passed**, focused suite **128 passed**, exe
    **3 passed**, combined **131 passed** under the ARM binary.
- **Stage 4 — OC Fullness Card A (2026-05-31):** audited `MfUsgOc` against
  USG-T 2.7 Output Control (`glo2basu1.f` SGWF2BAS7I/J/N) and hardened it.
  Implemented the `BOOTSTRAPPING` header — `__init__`/`write_file` now author and
  preserve it (previously `load` read the units but they were dropped on
  round-trip), written on the **first OC line** (the only place USG-T's setup
  parses it; the per-record reader rejects a standalone `BOOTSTRAPPING` line).
  Fixed `load` to keep **layer-qualified** `PRINT`/`SAVE HEAD`/`DRAWDOWN`/`CONC`
  actions (it previously truncated to two tokens) and to recapture
  **`DDREFERENCE`** from the period line. Added six tests (BOOTSTRAPPING header,
  per-SP `BOOTSTRAP`/`NOBOOTSTRAP`/`BOOTSTRAPSCALE`/`NOBOOTSTRAPSCALE`,
  CONC/BUDGET output blocks, `SAVE IBOUND`, layer-qualified, `DDREFERENCE`).
  **Decision: kept `✅ (intentionally not Full)`** with explicit gaps —
  `SAVE IBOUND` is commented out in USG-T 2.7 (solver rejects it; FloPy preserves
  the keyword); `FASTFORWARD`/`FASTFORWARDC` separate-line placement and
  `BOOTSTRAPPING` execution are not exe-verified; numeric-format OC rewrites as
  words. EVT/MDT/LAK untouched. See `USGT_STAGE4_OC_FULLNESS.md`. `-k mfusgoc`
  **7 passed**, focused suite **134 passed**, exe **3 passed**, combined
  **137 passed** under the USG-T 2.7 ARM binary.
  - **Polish follow-up (resolved):** (1) `write_file` now emits a
    DDREFERENCE-only period line (`period k step s ddreference`); previously such
    a period was dropped and the flag leaked into the next written period.
    (2) `check()` recognises the valid USG-T OC actions — the single-word
    toggles `BOOTSTRAP`/`NOBOOTSTRAP`/`BOOTSTRAPSCALE`/`NOBOOTSTRAPSCALE` and
    `DDREFERENCE`, and the keyword-value params `DELTAT`/`TMINAT`/`TMAXAT`/
    `TADJAT`/`TCUTAT`/`HCLOSE`/`BTOL`/`MXITER` **when a value is given** (a bare
    parametric keyword is flagged, since `SGWF2BAS7N` reads a value after it) —
    instead of emitting false "ignored" warnings, while still flagging genuinely
    unknown actions. (3) `check()` emits a specific warning that `SAVE IBOUND` is
    preserved by FloPy but rejected by USG-T 2.7 (write/load still preserve it).
    Four tests added; `-k mfusgoc` **11 passed**, focused suite **138 passed**,
    exe **3 passed**, combined **141 passed** under the ARM binary. OC stays
    `✅ (intentionally not Full)`.
- **Stage 4 — EVT Fullness Card B (2026-06-01):** audited `MfUsgEvt` against
  `gwf2evt8u1.f` and hardened it. Fixed a real round-trip bug — `load` read
  `IETFACTOR` but never passed it to the constructor, so it reset to 0 (and the
  `ETFACTOR` array was lost on the next write) — and made `write_file` emit the
  dataset-1 3-integer line (`NEVTOP IEVTCB IETFACTOR`) whenever transport is
  active and the `ETFACTOR` array when `ietfactor>0`. Added validation
  (`NEVTOP` 1..3, `ETFACTOR` length == MCOMP, `NEVTOP=2` structured `IEVT` layer
  range) and made the unsupported `ETS` zonal time-series fail explicitly
  (`NotImplementedError`). Six synthetic tests cover NEVTOP=1/2/3 (structured +
  unstructured `NEVTOP=2` with `MXNDEVT`; `IEVT` 0-based internal / 1-based
  file), per-SP reuse, transport `IETFACTOR` 0/<0/>0 with per-`MCOMP`
  `ETFACTOR`, and the negative cases; plus a USG-T 2.7 executable smoke
  (`test_usgt_exe_evt_from_scratch`). **Decision: kept `✅ (intentionally not
  Full)`** — gaps: ETS zonal time-series (unsupported) and `NPEVT` parameters
  (expanded-valid-write; note ETS array parameters are now *preserved* as of
  Stage 4.4A, but EVT's `NPEVT` still expands). OC/MDT/LAK untouched. See
  `USGT_STAGE4_EVT_FULLNESS.md`. `-k mfusgevt` **7 passed**, focused suite
  **144 passed**, exe **4 passed**, combined **148 passed** under the USG-T 2.7
  ARM binary.
  - **Review follow-up (resolved):** (1) a scalar `ETFACTOR` (e.g.
    `etfactor=2.5` with MCOMP=1) passed the length check but crashed
    `write_file` at `self.etfactor[icomp]`; `__init__` now normalizes
    `self.etfactor` to a 1-D array, so scalar (MCOMP=1) and array (MCOMP>1) both
    author/load/reload and an incompatible length still raises. (2) unstructured
    `NEVTOP=2` `IEVT` is now validated as a 0-based node index in `[0, NODES-1]`
    (file 1-based) via `node_count`; `< 0` or `>= NODES` raises (previously only
    the structured layer index was checked). Two tests added; `-k mfusgevt`
    **9 passed**, focused suite **146 passed**, exe **4 passed**, combined
    **150 passed** under the ARM binary. EVT stays `✅ (intentionally not Full)`.
- **Stage 4 — MDT Fullness Card C (2026-06-01):** audited `MfUsgMdt` against
  `gwt2mdtu1.for` and hardened it. Fixed three real bugs: `load` dropped
  `FRAHK`/`FRADARCY` (it upper-cased the header line but matched the lowercase
  keywords, so e.g. the Ex7 Multispecies `FRAHK` was lost on round-trip);
  `write_file(f=handle)` raised `NameError` (`f_obj` was only assigned when
  `f is None`, and it also closed a caller-supplied handle); and a stray
  `print(f"line={line}")` debug line. Added from-scratch authoring + round-trip
  for every main branch (header options parsed/written only when `IDPF==0`; base
  arrays with `VOLFRACMD` dropped when `IDPF!=0`; per-species `KDMD`/`DECAYMD`/
  `YIELDMD`/`DIFFMD`; `AIOLD1MD`/`AIOLD2MD` under `TSHIFTMD>0`; multi-species),
  plus validation (FRAHK⊕FRADARCY, IDPF-options, `MULTIFILE_MD` needs
  `imdtcf>0`, per-`MCOMP` list lengths → clear `ValueError`). Eight synthetic
  tests; the three Ex7 real-model round-trip/run tests are kept (no separate
  from-scratch MDT exe smoke — the Ex7 runs already exercise MDT execution).
  **Decision: kept `✅ (intentionally not Full)`** — gaps: the species loop uses
  `MCOMP` (chained-decay `NTCOMP>MCOMP` unverified) and the AI1/AI2 output
  binaries are authored but not read. **(Qualified by Stage 4.7B: MDT execution
  is covered by the three real Ex7 models; `NTCOMP>MCOMP` and the AI1/AI2 binary
  outputs stay manual tier.)** OC/EVT/LAK untouched. See
  `USGT_STAGE4_MDT_FULLNESS.md`. `-k mfusgmdt` **8 passed**, focused suite
  **154 passed**, exe **4 passed**, combined **158 passed** under the USG-T 2.7
  ARM binary.
  - **Review follow-up (resolved):** fixed a TSHIFTMD misalignment. USG-T reads
    AIOLD1MD/AIOLD2MD only when `TSHIFTMD > 1e-10`, but the writer used
    `tshiftmd > 0` for the AIOLD arrays and a fixed `{:9.2f}` keyword format that
    rounded a small valid value (e.g. `1e-6`) to `0.00` — so the solver read
    TSHIFTMD as 0.0, skipped AIOLD, and the file desynced. A module constant
    `MDT_TSHIFT_THRESHOLD = 1e-10` is now used consistently (constructor, writer,
    IDPF-options check, load), and the keyword is written with a general format
    (`{:15.7g}`) so small valid values survive. One test added
    (`test_mfusgmdt_tshiftmd_threshold`); `-k mfusgmdt` **9 passed**, focused
    suite **155 passed**, exe **4 passed**, combined **159 passed** under the ARM
    binary. MDT stays `✅ (intentionally not Full)`.

### Stage 3 — upstream-readiness pass (2026-05-31)

Guided by `USGT_STAGE3_COMPLETION_PLAN.md`. Card-by-card hardening toward an
honest, upstream-ready USG-T 2.7 story.

- **Card 1 — status audit:** added a per-package decision table to
  `USGT_roadmap.md`; relabeled `TIB` and `GSF` as `Raw/text round-trip` (no
  semantic constructor by design) rather than a bare checkmark.
- **Card 2 — parameter strategy (ETS/HFB/SGB/QRT/DRT):** original decision was
  to keep `Expanded valid write` (ETS array parameters expand to concrete arrays
  and write `NPETS=0`) and explicit `NotImplementedError` for list parameters
  (`NPSGB`/`NPQRT`/`NPDRT` via `UPARLSTAL`, `NPHFB`). Fortran audit: `parutl7.f`
  (`UPARLSTAL`/`UPARLSTRP`/`UPARLSTSUB` list params) and `mfparbc` (ETS/EVT
  array params). Nothing writes incomplete parametric syntax. → **Superseded for
  ETS by Stage 4.4A** (below): ETS array parameters are now *preserved* on
  write/reload; the list-parameter packages still keep their explicit failures.
- **Stage 4.4A — ETS array-parameter preservation (executed):** ETS no longer
  expands by default — `MfUsgEts.load` preserves the parsed parameter
  definitions (`self.parameters`) and per-period activation records
  (`self.evtr_parm`), and `write_file` re-emits `NPETS>0` in item 2a, the
  definition blocks, and the activation records (incl. `INSTANCES`), while
  ETSS/ETSX/IETS/PXDP/PETM stay plain arrays (the mix the Fortran allows). USG-T
  reads `NPETS` from item 2a (`UPARARRAL` called with `IN=-1`), so no
  `PARAMETER` line is written. New shared helper
  `flopy/mfusg/_usgt_parameters.py` adds the array-parameter **write** side and
  reuses `ModflowParBc` as the parser (no second parser; no ad-hoc strings).
  Opt-in `expand_parameters=True` keeps the legacy expanded path; from-scratch
  parameter *authoring* (`npets>0` without loaded defs) still raised
  `NotImplementedError` **at this stage** (later superseded — see Stage 4.6C-D
  below — which adds from-scratch authoring and replaces that error with a
  `ValueError`). At Stage 4.4A ETS stayed ⚠️ Partial / not `Full`. Tests: `-k
  mfusgets` **10 passed** (4 new preservation/instances tests; the old
  expand test now opts in via `expand_parameters=True`); focused **169**, exe
  **4**, combined **173** (ARM). The list-parameter write path was then
  implemented for HFB (Stage 4.4B, below); SGB/DRT/QRT remain pending. See
  `USGT_STAGE4_04_PARAMETERS_ETS.md`.
- **Stage 4.4B — HFB list-parameter preservation (executed):** HFB uses MODFLOW
  *list* parameters (`UPARLSTRP`/`UPARLSTSUB`), a different grammar from ETS:
  each parameter owns `NLST` barrier rows and its value scales `HYDCHR`.
  `MfUsgHfb.load` now preserves parameterized files — it stores the definitions
  (`self.parameters = {name: {"partyp","parval","nlst","data"}}`, barrier rows
  0-based), the non-parametric barriers (`self.hfb_data`), and the
  active-parameter names (`self.acthfb_names`); `write_file` re-emits the
  definition blocks, the non-parametric barriers, and `NACTHFB` + active names
  (barrier rows 1-based on file). The shared helper
  `flopy/mfusg/_usgt_parameters.py` gains list-parameter header/activation
  read+write functions (reusable by SGB/DRT/QRT later); the package keeps its own
  barrier-row reader/writer. Not promoted to `Full`: from-scratch parameter
  authoring, `TRANSIENT_HFB`+`NPHFB>0` (the Fortran would redefine params each SP
  under `ITERP=1`), and parameter `INSTANCES` (the Fortran aborts) all raise
  `NotImplementedError`; non-parametric HFB is unchanged. **(Superseded by Stage
  4.6C-A: from-scratch `NPHFB>0` authoring is now supported — `parameters=`/
  `acthfb_names`, no-defs → `ValueError`; only `TRANSIENT_HFB`+`NPHFB>0` and
  `INSTANCES` remain `NotImplementedError`.)** Tests: `-k mfusghfb`
  **8 passed** (5 new: unstructured/structured round-trip, params+non-param mix,
  from-scratch fail, transient+params fail; 3 non-parametric regressions kept);
  focused **173**, exe **4**, combined **177** (ARM). See
  `USGT_STAGE4_04_PARAMETERS_HFB.md`.
- **Stage 4.4B follow-up — HFB list controls (executed):** review found that a
  valid HFB file may begin a barrier list with `SFAC`/`OPEN/CLOSE`/`EXTERNAL`
  (per `SGWF2HFB7RL`/`SGWF2HFB7RLU`), which the previous loader crashed on with a
  raw `ValueError`. `MfUsgHfb._read_hfb_rows` now consumes these via the shared
  `_usgt_list.begin_list_block` — the same helper SGB/QRT/DRT use, **reused
  unchanged** — for both the per-parameter `NLST` rows and the non-parametric
  `NHFBNP` rows: `SFAC` scales `HYDCHR` per block, `OPEN/CLOSE` resolves against
  `model_ws` (quoted names supported), `EXTERNAL` resolves via `ext_unit_dict`
  (unresolvable → `NotImplementedError`, not `ValueError`). The writer still emits
  expanded inline rows (round-trip is semantically exact: `FACTOR*SFAC` baked in,
  `PARVAL` preserved). `write_file` now also requires `nacthfb ==
  len(acthfb_names)` (else `ValueError`). Tests: `-k mfusghfb` **15 passed** (7
  new: SFAC non-param/param/mixed, OPEN/CLOSE plain+quoted, EXTERNAL positive,
  EXTERNAL-without-dict fail, nacthfb-mismatch fail); SGB/QRT/DRT `_usgt_list`
  regressions green; focused **180**, exe **4**, combined **184** (ARM). See
  `USGT_STAGE4_04_PARAMETERS_HFB.md`.
- **Stage 4.4B polish — HFB parameter writer validation (executed):** the writer
  only guarded `parameters is None`, so a `NPHFB>0` header could still be written
  with no body from `parameters={}` or an inconsistent dict (a partial, invalid
  file). `write_file` now validates the preserved parameter state up front (new
  `_validate_parameter_write`, before the file is opened): from-scratch authoring
  (`parameters` `None`/empty) raises `NotImplementedError`; inconsistent
  definitions raise `ValueError` — `len(parameters) != NPHFB`, a def missing
  `partyp`/`parval`/`nlst`/`data`, `len(data) != nlst`, `nacthfb !=
  len(acthfb_names)`, or an active name not defined (case-insensitive). Files
  read by `load` satisfy these invariants, so valid round-trips are unaffected.
  Tests: `-k mfusghfb` **19 passed** (4 new negative tests, incl. an assertion
  that no partial file is written); focused **184**, exe **4**, combined **188**
  (ARM). See `USGT_STAGE4_04_PARAMETERS_HFB.md`.
- **Stage 4.4C — SGB list-parameter preservation (executed):** SGB `NPSGB>0`
  list parameters now load → write → reload with their syntax intact.
  `MfUsgSgb.load` consumes the leading `PARAMETER NPSGB MXS` record (`UPARLSTAL`),
  stores the per-parameter definitions (`UPARLSTRP`: name/partyp/parval/nlst +
  `NLST` `NODE GRADIENT [aux]` rows, 0-based) in `self.parameters` and the per-SP
  active-parameter names (`UPARLSTSUB`) in `self.active_params`, and keeps `MXS`;
  `write_file` re-emits all of it after validating the state up front. SFAC is
  inert on the gradient (Fortran ISCLOC=2 scales a dummy column), AUX is
  preserved, and `ITMP<0` reuse is kept (written expanded, matching the existing
  non-parametric behavior). The shared helper `_usgt_parameters.py` gains
  `read_list_parameter_count` / `write_list_parameter_count` (the `PARAMETER NP
  MXL` record); the existing list-parameter header/activation helpers are reused
  unchanged; SGB keeps its own `_read_sgb_rows`/`_write_sgb_rows`. Not promoted to
  `Full` on the parametric axis: parameter `INSTANCES` (Fortran-supported) and
  from-scratch parameter authoring raise `NotImplementedError`; inconsistent
  state raises `ValueError` (no partial file). **(Superseded by Stage 4.6C-B:
  from-scratch *definition* authoring is now supported — `parameters=`, no-defs
  → `ValueError`; active SGB params — per-SP `NP>0`/`active_params`/`INSTANCES`
  — stay `NotImplementedError` due to the Fortran `SGB`/`G` type conflict.)**
  Non-parametric SGB unchanged.
  Tests: `-k mfusgsgb` **14 passed** (9 new: round-trip, mixed non-param+active,
  reuse+active, AUX, SFAC-inert, OPEN/CLOSE, INSTANCES fail, from-scratch fail,
  inconsistent fail; the old parameters-fail test superseded); `-k "mfusgsgb or
  usgt_list"` **17**; focused **192**, exe **4**, combined **196** (ARM). DRT/QRT
  remain explicit-fail. See `USGT_STAGE4_04_PARAMETERS_SGB.md`.
- **Stage 4.4C review follow-up — SGB active parameters are unsupported
  (executed; supersedes the active-parameter claims above):** the review found a
  real USG-T 2.7 incompatibility. SGB parameter *definitions* are read with
  `PARTYP='SGB'` (`UPARLSTRP`, glo2sgbu1.f:97; `parutl7.f:684` enforces
  `PARTYP==PTYPX='SGB'`), but *activations* are read with `PTYP='G'`
  (`UPARLSTSUB`, glo2sgbu1.f:185; `parutl7.f:800` enforces `PARTYP==PTYP='G'`).
  A parameter has one `PARTYP`, so any active SGB parameter trips "Parameter type
  conflict" and aborts the run — i.e. USG-T 2.7 cannot execute an activated SGB
  parameter (a Fortran bug). So SGB is now **definition-preserving only**:
  `NPSGB>0` definitions round-trip, but a per-SP `NP>0` (and `INSTANCES`) raises
  `NotImplementedError` on load/write with a message citing the `SGB`/`G`
  mismatch. The writer was also hardened — definitions with `MXS<=0`
  (e.g. a from-scratch `PARAMETER 1 0`) or `MXS <` the total definition rows
  raise `ValueError`, with no partial file. Tests reworked: `-k mfusgsgb` **15
  passed** (4 definition-preserving + active-unsupported + INSTANCES + 3
  MXS/consistency + constructed-active fail); `-k "mfusgsgb or usgt_list"`
  **18**; focused **193**, exe **4**, combined **197** (ARM). See
  `USGT_STAGE4_04_PARAMETERS_SGB.md`.
- **Stage 4.4D — DRT list-parameter preservation (executed):** following the SGB
  lesson, the Fortran was audited *first*: DRT defines parameters with
  `PARTYP='DRT'` (`UPARLSTRP`, gwf2drt8u.f:135) and activates them with the same
  `PARTYP='DRT'` (`SGWF2DRT8LS`, gwf2drt8u.f:1108/1133) — **consistent**, so
  active DRT parameters are valid (unlike SGB). DRT `NPDRT>0` parameters now
  load → write → reload with their syntax intact, including **activations** and
  **per-row RETURNFLOW recipients / spreading blocks** (the crucial bit: a
  parameter definition's drain rows carry their own recipient lists). `NPDRT`/
  `MXL` live in item 1 (no separate `PARAMETER` line); the parameter value scales
  `COND` (`IPVL=5`); AUX/CHANGEC preserved; `ITMP<0` reuse kept. Implementation
  reuses the shared list-parameter header/activation helpers and factors the
  drain-row reader into `_read_drain_rows` (shared by definitions and
  non-parametric rows, so recipients are parsed identically). Not promoted to
  `Full` on the parametric axis: from-scratch authoring and `INSTANCES`
  (Fortran-supported) raise `NotImplementedError`; `MXL<=0`/`MXL`-too-small and
  inconsistent definitions raise `ValueError` (no partial file). A latent bug was
  fixed in passing: the per-SP header is `ITMP NP` only when `NPDRT>0`, else just
  `ITMP` (the old loader read `NP` unconditionally; it now reads it only with
  parameters, so inline `Stress Period` comments no longer misparse).
  Non-parametric DRT unchanged. Tests: `-k mfusgdrt` **21 passed** (10 new:
  round-trip, spread recipients, mixed+active, reuse+active, SFAC, INSTANCES fail,
  from-scratch fail, MXL fail, inconsistent fail, undefined-active fail);
  `-k "mfusgdrt or usgt_list"` **24**; focused **202**, exe **4**, combined
  **206** (ARM). QRT remains explicit-fail. See
  `USGT_STAGE4_04_PARAMETERS_DRT.md`.
- **Stage 4.4D review follow-up — DRT MXADRT + SPREAD honesty (executed):**
  three review fixes. **(P1)** `write_file` sized `MXADRT` to the max
  non-parametric row count only; the Fortran increments `NDRTCL` by each active
  parameter's `NLST` and aborts if `NDRTCL > MXADRT` (`SGWF2DRT8LS`,
  gwf2drt8u.f:1173-1174), so an activated period was under-sized. `MXADRT` is now
  `_max_active_drains()` = max over periods of `non-parametric rows + Σ(nlst of
  active params)` (with `ITMP<0` reuse carrying the previous count). The roundtrip
  test now asserts `MXADRT=2`, and a new test covers two active params
  (`NLST` 2+1) ⇒ `MXADRT=4`. **(P2)** activated SPREAD (`NR<0`) parameter
  recipients are documented as **structural-round-trip only, not
  execution-guaranteed**: USG-T copies `DRTF` but not `NodDRT` on activation, and
  the spreading consumer walks `NodDRT` sequentially, so FloPy preserves
  recipients on load/write but does not claim every activated-SPREAD case runs
  (inline `NR>0` recipients travel in `DRTF` and are fine). **(P3)** the stale
  `USGT_roadmap.md` Gap §7 (which still said `NPDRT>0` fails explicitly) is
  updated. Only `MfUsgDrt` touched in code. Tests: `-k mfusgdrt` **22 passed**;
  `-k "mfusgdrt or usgt_list"` **25**; focused **203**, exe **4**, combined
  **207** (ARM). See `USGT_STAGE4_04_PARAMETERS_DRT.md`.
- **Stage 4.4E — QRT list-parameter preservation, structural-only (executed):**
  completes the list-parameter family. Audit-first, per the SGB/DRT lessons:
  QRT is type-consistent (def + activation both `PARTYP='QRT'`,
  gwf2QRT8u.f:183/:1118), so active QRT params are type-valid. But the audit
  found **the parameter value scales the wrong field**: `SGWF2QRT8LS` uses
  `IPVL=5`, scaling `QRTF(5)=NumRT` (recipient count), not `QRTF(4)=Q` — a
  Fortran bug (`SFAC` correctly scales `Q` at `ISCLOC=4`); and, like DRT,
  `NodQRT` is not copied on activation. So QRT is classified **structural
  round-trip preserving, not execution-guaranteed** (honest, not "semantic
  full"). `NPQRT>0` definitions (with recipient `U1DINT` blocks read after the
  rows), `MXAQRT` (active total per period), `MXRTCELLS` (definition recipients),
  and per-SP `ITMP NP` activations all round-trip; FloPy does **not** apply the
  parameter value to `Q`. From-scratch parameter authoring / `INSTANCES` →
  `NotImplementedError`; `MXL`/consistency → `ValueError` (`TRANSIENTQ` is now
  supported — Stage 4.5A, below).
  Reuses the shared list-parameter helpers + a factored `_read_sink_rows`.
  Only `MfUsgQrt` touched in code. Tests: `-k mfusgqrt` **18 passed** (10 new);
  `-k "mfusgqrt or usgt_list"` **21**; focused **213**, exe **4**, combined
  **217** (ARM). See `USGT_STAGE4_04_PARAMETERS_QRT.md`.
- **Stage 4.4E review follow-up — QRT/DRT active-name case-insensitive sizing
  (executed):** QRT/DRT validate active parameter names case-insensitively (like
  the Fortran's `UPCASE`), but the `MXAQRT`/`MXADRT` sizing helpers
  (`_max_active_sinks`/`_max_active_drains`) looked up `parameters.get(name)`
  case-sensitively — so a definition `qp`/`dp` activated as `QP`/`DP` passed
  validation yet its `NLST` was dropped from the header, risking a Fortran abort
  (`NQRTCL > MXAQRT` / `NDRTCL > MXADRT`). Both now resolve the definition via a
  shared `resolve_list_parameter` helper (added to `_usgt_parameters.py`).
  Additionally, activating the same parameter more than once in a stress period
  (case-insensitively) now raises `ValueError` up front (the Fortran aborts
  "already activated"). Only `MfUsgQrt`/`MfUsgDrt` and the shared helper touched.
  Tests: 4 new (QRT/DRT case-insensitive `MXAQRT/MXADRT=2`; QRT/DRT duplicate
  activation → `ValueError`); `-k mfusgqrt` **20**, `-k mfusgdrt` **24**,
  `-k "mfusgqrt or mfusgdrt or usgt_list"` **47**; focused **217**, exe **4**,
  combined **221** (ARM). See `USGT_STAGE4_04_PARAMETERS_QRT.md` /
  `USGT_STAGE4_04_PARAMETERS_DRT.md`.
- **Stage 4.4 final polish — HFB duplicate-active guard (executed):** closes the
  consistency gap left by the QRT/DRT follow-up. HFB already validated active
  names case-insensitively, but did not reject the same parameter being activated
  more than once. `MfUsgHfb._validate_parameter_write` now raises `ValueError`
  before the file is opened when `acthfb_names` repeats a parameter
  (case-insensitive), matching the Fortran `SGWF2HFB7SUB` "already activated"
  abort (`IACTIVE(IP)>0`). All four list-parameter packages (HFB/SGB/DRT/QRT) are
  now consistent on duplicate activation. Only `mfusghfb.py` touched. Tests: 1 new
  (`test_mfusghfb_param_write_duplicate_active_fails`); `-k mfusghfb` **20**,
  focused **218**, exe **4**, combined **222** (ARM). See
  `USGT_STAGE4_04_PARAMETERS_HFB.md`.
- **Stage 4.5A — QRT `TRANSIENTQ` support (executed):** replaced QRT's explicit
  `NotImplementedError` for `TRANSIENTQ` with real semantic support. Fortran
  audit (`gwf2QRT8u.f`): the inline block is read in `GWF2QRT8U1AR` after the
  parameter definitions and before stress periods — a times control line
  (`IQRTUN CNSTM`) + `NBDQTIM` times, then a values control line + exactly
  `MXAQRT` rows of `(node, NBDQTIM values)`; `GWF2QRT8U1AD` overrides
  `QRTF(4)=Q` only (recipients `QRTF(5)`/`QRTF(6)` are untouched, answering "what
  varies: Q, not recipients"); `NBDQTIM<0` selects staircasing; `IQRTN` is read
  and printed but unused in `AD` (the series is applied positionally, so it is an
  informational node tag). `MfUsgQrt` gains `transientq_times`/`values`/`nodes`/
  `staircase` + `times_mult`/`values_mult`, preserved raw on load → write →
  reload and authorable from scratch; nodes are 0-based internal / 1-based file;
  the writer emits `IQRTUN` = the package's own unit so the data are inline and
  runnable, and writes `TRANSIENTQ` last on item 1 (its Fortran branch does not
  loop back to read further options). Explicit failures (no partial file):
  `TRANSIENTQ` + `NPQRT>0` (the Fortran reads `BDQV` past its `(NBDQTIM, MXAQRT)`
  allocation when `MXQRT=MXAQRT+MXL>MXAQRT`), external-unit `TRANSIENTQ` data,
  and dimension mismatch. Only `mfusgqrt.py` touched. Tests: 6 new + the existing
  unsupported-modes test repurposed to the `NPQRT>0` combo; `-k mfusgqrt` **26**,
  focused **224**, exe **4**, combined **228** (ARM). Empirically verified at the
  FloPy round-trip level and against the line-by-line Fortran read order; an
  actual USG-T execution of a `TRANSIENTQ` model was not run (it needs a
  from-scratch unstructured QRT model, beyond the synthetic scope). See
  `USGT_STAGE4_05_QRT_TRANSIENTQ.md`.
- **Stage 4.5A review follow-up — TRANSIENTQ contract guards (executed):** closed
  two gaps where a malformed/unsupported file was accepted silently instead of
  failing. (1) **External-unit data** — `_read_transientq_block` reads `IQRTUN`
  on each control line but previously discarded it, so an external-unit reference
  was misread as inline. It now validates `IQRTUN` against the QRT package's
  inline unit (resolved from the NAM via `model.get_ext_dict_attr(...,
  pop_key=False)` so the end-of-load lookup still pops the key, else
  `_defaultunit()`; consistent with `write_file`'s `self.unit_number[0]`) and
  raises `NotImplementedError` — on **both** control lines, before any data is
  interpreted as inline. (2) **Last-option rule** — `_parse_header` now rejects
  any token after `TRANSIENTQ <±NBDQTIM>` with `ValueError`, since the Fortran
  `TRANSIENTQ` branch does not loop back (USG-T would silently ignore trailing
  options). Also added non-negative 0-based integer validation for
  `transientq_nodes` on write (the upper bound is intentionally not range-checked,
  consistent with `recipient_nodes`). Only `mfusgqrt.py` touched. Tests: 5 new
  (external times/values, trailing option, negative node, non-unit `CNSTM`
  round-trip); `-k mfusgqrt` **31**, focused **229**, exe **4**, combined **233**
  (ARM). See `USGT_STAGE4_05_QRT_TRANSIENTQ.md`.
- **Stage 4.5B — DRT/QRT recipient-node U1DINT EXTERNAL/OPEN-CLOSE (executed):**
  closes the last Stage 4.5 gap. Audit: both packages read recipient nodes with
  `U1DINT` (`gwf2QRT8u.f:1057` `CALL U1DINT(NodQRT(IRT),...)`;
  `gwf2drt8u.f:833`/`:1005` `CALL U1DINT(NodDRT(IRTSTRT),...)`), and `U1DINT`
  (utl7u1.f) honors `CONSTANT`/`INTERNAL`/`EXTERNAL <unit>`/`OPEN/CLOSE <fname>`
  with an `ICNSTNT FMTIN IPRN` tail and an `ICNSTNT` multiplier — so external
  controls apply to recipient lists like any U1DINT array. `read_u1dint_list`
  (`_usgt_returnflow.py`) previously rejected `EXTERNAL`/`OPEN-CLOSE`; it now
  resolves them, reusing `_usgt_list._resolve_external_filename` and a new shared
  `parse_open_close` (factored out of `_open_close_filename`, returning the
  filename **and** the remaining `ICNSTNT FMTIN IPRN` tokens, quote-aware incl.
  spaces). Both DRT (spreading `NR<0`) and QRT call the single helper —
  `model`/`ext_unit_dict` are threaded through `_parse_drain_tokens` and
  `_read_sink_rows` — so no logic is duplicated. Internal node ids stay 0-based,
  the file 1-based. Write is unchanged: recipients are always expanded inline
  `INTERNAL (FREE)` 1-based (`Expanded valid write`); EXTERNAL/OPEN-CLOSE are not
  preserved. An `EXTERNAL` unit absent from `ext_unit_dict` raises an actionable
  `NotImplementedError` (not a raw `ValueError` or a silent mis-read). Touched
  `_usgt_returnflow.py`, `_usgt_list.py`, `mfusgqrt.py`, `mfusgdrt.py`. Tests: 5
  new (DRT/QRT EXTERNAL incl. write-back-inline assertions; QRT OPEN/CLOSE with a
  double-quoted name containing a space; DRT OPEN/CLOSE; unresolved-EXTERNAL
  fail); `-k "mfusgdrt or mfusgqrt or usgt_recipient"` **60**, focused **234**,
  exe **4**, combined **238** (ARM). See
  `USGT_STAGE4_05_QRT_DRT_RARE_CONTROLS.md`.
- **Stage 4.5B polish — recipient U1DINT control-tail FMTIN hardening
  (executed):** the first cut read every recipient list free-format and ignored
  `FMTIN`. But `U1DINT` (utl7u1.f, `LOCAT>0`) reads `JJ` integers *with* `FMTIN`,
  list-directed only when `FMTIN == (FREE)`. `read_u1dint_list` now parses the
  `ICNSTNT FMTIN IPRN` tail explicitly (`_parse_u1dint_tail`) for `INTERNAL` /
  `EXTERNAL` / `OPEN-CLOSE`: it supports `(FREE)` (the only format FloPy writes),
  keeps the abbreviated keyword-only form as a `(FREE)` read convenience (decided
  to keep; docs now say recipient U1DINT is *free-format only*), applies the
  `ICNSTNT` multiplier when non-zero, and **rejects a fixed Fortran `FMTIN`**
  (e.g. `(10I8)`) with an actionable `NotImplementedError` instead of
  free-parsing it silently. `FMTIN` is validated *before* any EXTERNAL/OPEN-CLOSE
  file is opened, and the opened-file read is wrapped in `try/finally`, so a bad
  format or an unexpected EOF never leaks a file descriptor. Only
  `_usgt_returnflow.py` touched in code. Tests: 4 new (EXTERNAL/OPEN-CLOSE with
  the full `1 (FREE) -1` tail; `ICNSTNT=10` multiplier; `(10I8)` →
  `NotImplementedError`); abbreviated-form tests stay green. `-k "mfusgdrt or
  mfusgqrt or usgt_recipient"` **64**, focused **238**, exe **4**, combined
  **242** (ARM). See `USGT_STAGE4_05_QRT_DRT_RARE_CONTROLS.md`.
- **Stage 4.6A — STR/SUB/SWT compatibility guard on unstructured MfUsg
  (executed):** the final gap audit (`USGT_STAGE4_09_FINAL_GAP_AUDIT.md`) flagged
  the base-class compatibility packages as the one place a USG-T model could be
  written silently wrong. New `flopy/mfusg/mfusgcompat.py` defines thin guarded
  wrappers `MfUsgStr`/`MfUsgSub`/`MfUsgSwt` (registered in
  `MfUsg.mfnam_packages`) that raise `NotImplementedError` on **load and
  authoring** for an unstructured `MfUsg` model (`version=="mfusg"` and `not
  structured`), before any read/write — no partial file. Structured `MfUsg`
  delegates to the base class and plain `flopy.modflow.Modflow` is unaffected.
  **SFR is deliberately not guarded**: the original "guard all four" plan was too
  aggressive — `examples/data/freyberg_usg` is a DISU model that **uses SFR** and
  is loaded → written → run via base `ModflowSfr2` in `autotest/test_usg.py`, so
  unstructured SFR is empirically supported and a blanket guard would break those
  passing tests. SFR stays compatibility/base support (DISU-validated via
  `freyberg_usg`), *not* a Full USG-T transport claim; **FHB/GAGE** untouched
  (Ex8). Code touched: `mfusgcompat.py` (new), `mfusg.py` (register STR/SUB/SWT),
  `__init__.py` (exports). *(Superseded for STR by Stage 5.SMOKE: `MfUsgStr`
  was removed and STR is registered on the base `ModflowStr` again, as
  upstream; SUB and SWT keep their guards.)* 3 tests (`-k compat`): load guard, write/authoring
  guard, and a no-op + SFR/FHB/GAGE-registry-untouched check; `freyberg_usg` SFR
  tests still pass; focused **241**, combined **245** (ARM). See
  `USGT_STAGE4_09_FINAL_GAP_AUDIT.md` / `USGT_STAGE4_07_COMPAT_PACKAGES.md`.
- **Stage 4.6B — DRT from-scratch `NPDRT>0` parameter authoring (executed):**
  promotes DRT from *parameter-preserving only* to **from-scratch authoring** (the
  pilot for the shared parameter path that 4.6C reuses). The on-file format is
  identical to the preservation path (same `UPARLSTRP`/activation/row writers, all
  Fortran-audited and round-tripped in Stage 4.4D), so this is purely a FloPy-side
  ergonomics + validation change in `mfusgdrt.py`. A new `_normalize_param`
  canonicalizes each definition (accepts `data` as a recarray *or* any array-like
  the active dtype can build; computes `nlst` and defaults `recipient_nodes` when
  omitted; `partyp` defaults to / is validated `DRT`); `_validate_parameter_write`
  now resolves `MXL` (`= Σ nlst` when omitted, else validated `≥` total) and
  validates `active_params` (stress period `0..nper-1`, names defined
  case-insensitively, no duplicate activation) — all before the file is opened, so
  no partial file. The old `NotImplementedError` "cannot author from scratch" is
  replaced; `active_params` with no definitions now raises `ValueError`.
  `INSTANCES` stays unsupported; activated `SPREAD` (`NR<0`) stays
  structural-round-trip-only (`NodDRT` not copied on activation). Only
  `mfusgdrt.py` touched. Tests: 7 new authoring tests (simple, RETURNFLOW+CHANGEC+
  AUX+recipients, mixed non-param+active, MXL-auto, partyp/kper/recipients-without-
  RETURNFLOW negatives) + 1 repurposed (`_from_scratch_fails` →
  `_active_without_defs_fails`); the Stage 4.4D preservation tests stay green.
  `-k mfusgdrt` **34**, focused **248**, exe **4**, combined **252** (ARM).
  Verified at the FloPy round-trip + Fortran-format level (a from-scratch
  parametric DRT was not exe-run — it needs a full from-scratch DISU model). See
  `USGT_STAGE4_10_DRT_PARAMETER_AUTHORING.md`.
- **Stage 4.6B review follow-up — authoring contract hardening (executed):** the
  review found the from-scratch path could still write definitions/nodes the
  Fortran would mis-handle. Grounded in `parutl7.f` `UPARLSTRP` (`PARNAM` read as
  one `URWORD` word into a `CHARACTER*10` buffer and upper-cased; `PARVAL` read
  as one numeric token), `mfusgdrt.py` now validates, before opening the file:
  parameter/active **names** are single whitespace-free tokens ≤ 10 chars and
  **unique case-insensitively** (rejects `dp`/`DP` definition collisions);
  **`parval`** is a number or a single token (rejects `"1 2"`/blank); and
  parametric `data["node"]` / `recipient_nodes` are **non-negative** 0-based
  integers. Helpers `_check_param_name` / `_check_parval`. Only `mfusgdrt.py`
  touched; no DRT status change (contract hardening). +5 negative tests;
  `-k mfusgdrt` **39**, focused **253**, exe **4**, combined **257** (ARM). See
  `USGT_STAGE4_10_DRT_PARAMETER_AUTHORING.md`.
- **Stage 4.6C-A — HFB from-scratch `NPHFB>0` parameter authoring (executed):**
  promotes `MfUsgHfb` from parameter-preserving-only to from-scratch authoring
  for non-transient HFB, reusing the DRT 4.6B pattern. The on-file format is
  unchanged (same `UPARLSTRP`/activation/row writers, Fortran-audited +
  round-tripped in 4.4B), so this is a FloPy-side ergonomics + validation change.
  New `_normalize_param` canonicalizes each definition (`partyp` defaults to / is
  validated `HFB` — preserving the loaded casing; `data` recarray or array-like
  built with the active barrier dtype, structured or unstructured; `nlst`
  computed/validated; barrier indices non-negative); `_validate_parameter_write`
  auto-computes the counts (`NPHFB=len(params)`, `MXFBP=Σnlst`,
  `NACTHFB=len(acthfb_names)`), checks duplicate definition names and active-name
  validity, and returns the canonical state; `write_file` triggers the parameter
  path on any parameter intent and writes the auto counts. The old
  `NotImplementedError` "cannot author from scratch" is replaced — `NPHFB>0`/
  active-names with no defs now raises `ValueError`. To avoid duplication, the
  name/`parval` validators were factored into `_usgt_parameters`
  (`check_parameter_name`/`check_parval`, the latter accepting any `numbers.Real`)
  and DRT now delegates to them (its 4.6B tests are the regression). Sizing
  verified against `gwf2hfb7u1.f` (`MXHFB = NHFBNP + 2*MXFBP`; `PARTYP='HFB '`).
  `TRANSIENT_HFB`+params and `INSTANCES` stay `NotImplementedError`. Touched
  `mfusghfb.py`, `_usgt_parameters.py`, `mfusgdrt.py`. Tests: 10 new (unstructured
  + structured + mixed + auto-counts authoring; duplicate-def/bad-name/bad-parval/
  empty-data/mxfb-too-small/negative-index negatives) + 1 repurposed; preservation
  tests stay green. `-k mfusghfb` **30**, focused **263**, exe **4**, combined
  **267** (ARM). Verified at the FloPy round-trip + Fortran-format level. See
  `USGT_STAGE4_11_HFB_PARAMETER_AUTHORING.md`.
- **Stage 4.6C-B — SGB from-scratch parameter-*definition* authoring (executed):**
  promotes `MfUsgSgb` from definition-preserving-only to from-scratch *definition*
  authoring, reusing the DRT/HFB pattern. **Active SGB parameters stay
  unsupported** by design — USG-T 2.7 reads SGB defs with `PARTYP='SGB'`
  (glo2sgbu1.f:97) but activates them as `PTYP='G'` (glo2sgbu1.f:185), a type
  conflict that aborts the run — so the writer emits `NP=0` every period and any
  activation (`active_params` / per-SP `NP>0`) raises `NotImplementedError`. New
  `_normalize_param` canonicalizes each definition (`partyp` default/validated
  `SGB`, casing preserved; `data` recarray or array-like with the active SGB dtype
  incl. AUX; `nlst` computed/validated; non-negative nodes) via the shared
  `check_parameter_name`/`check_parval`; `_validate_parameter_write` auto-computes
  `MXS = Σ nlst` (validated if given), checks duplicate definition names, and
  returns `(params, mxs)`. A subtle latent bug exposed by definition-only
  authoring was fixed: an empty stress period now writes `ITMP=0` (zero rows)
  until non-param rows have appeared (then `ITMP=-1` reuse), so a definition-only
  file reloads to a non-empty stress-period dict instead of crashing `MfList`.
  The old `MXS<=0 -> ValueError` is replaced by auto-compute. Only `mfusgsgb.py`
  (+ the shared `_usgt_parameters` docstring) touched; QRT/DRT/HFB/ETS untouched.
  Tests: 9 new (from-scratch / AUX / mixed / auto-counts authoring; duplicate-
  names/bad-name/bad-parval/empty-data/negative-node negatives) + 1 repurposed
  (`_mxs_zero_fails` → `_mxs_zero_auto_computes`); the active-param + preservation
  tests stay green. `-k mfusgsgb` **24**, focused **272**, exe **4**, combined
  **276** (ARM). See `USGT_STAGE4_12_SGB_PARAMETER_AUTHORING.md`.
- **Stage 4.6C-C — QRT from-scratch list-parameter authoring (structural,
  executed):** completes the list-parameter from-scratch family (DRT/HFB/SGB/QRT)
  by promoting `MfUsgQrt` from structural-preserving-only to from-scratch
  structural authoring, reusing the shared pattern. The on-file format is
  unchanged (same `UPARLSTRP`/activation/sink-block writers, round-tripped in
  4.4E), so this is a FloPy-side ergonomics + validation change in `mfusgqrt.py`.
  New `_normalize_param` canonicalizes each definition (`partyp` default/validated
  `QRT`, casing preserved; `data` recarray or array-like with the active QRT
  dtype; `nlst`/`recipient_nodes` computed/validated; non-negative nodes +
  recipients; recipients require `RETURNFLOW`) via the shared
  `check_parameter_name`/`check_parval`; `_validate_parameter_write` auto-computes
  `MXL=Σnlst`, checks duplicate definition names and `active_params` (kper range,
  case-insensitive names, no per-SP duplicates), and returns `(params, mxl)`;
  `write_file`/`_max_active_sinks`/`_max_rt_cells` consume the canonical state.
  The old from-scratch `NotImplementedError` is replaced (active-without-defs →
  `ValueError`). **Structural only** — an activated QRT parameter round-trips but
  is *not* execution-guaranteed (the Fortran scales `QRTF(5)=NumRT` not `Q`, and
  `NodQRT` is not copied on activation); `INSTANCES` and `TRANSIENTQ`+`NPQRT>0`
  stay `NotImplementedError`. Only `mfusgqrt.py` touched; DRT/HFB/SGB/ETS
  untouched. Tests: 10 new (from-scratch / returnflow-recipients / mixed /
  auto-MXL / active-case-insensitive authoring; partyp/dup-def/bad-name-or-parval/
  kper/negative-node-or-recipient negatives) + 1 repurposed; preservation +
  TRANSIENTQ + recipient-control tests stay green. `-k mfusgqrt` **47**, focused
  **282**, exe **4**, combined **286** (ARM). See
  `USGT_STAGE4_13_QRT_PARAMETER_AUTHORING.md`.
- **Stage 4.6C-D — ETS from-scratch *array*-parameter authoring (executed):**
  completes the parameter from-scratch authoring family by promoting `MfUsgEts`
  from preserving-only to from-scratch authoring of the ETSR array parameter.
  ETS uses MODFLOW **array** parameters (`ModflowParBc` / `UPARARRRP`), **not**
  the list-parameter family, so this deliberately does *not* reuse the
  `_normalize_param` pattern: a new shared `build_array_parameter_bc_parms`
  (in `_usgt_parameters.py`, reusing `check_parameter_name`/`check_parval`) turns
  an ergonomic `parameters={name: {parval, clusters | instances}}` dict into a
  validated `ModflowParBc.bc_parms` (names, `parval`, partyp=`ets`, per-instance
  `nclu`, non-empty clusters, positive-integer zones, `ALL`→empty). In
  `mfusgets.py`, `_resolve_parameters` accepts an ergonomic dict (→ `ModflowParBc`)
  or a preserved `ModflowParBc`, auto-computes `NPETS=len(defs)`, and
  `_validate_active_params` checks `evtr_parm` (first period must activate — no
  `INETSR=-1` first parametric period; names defined case-insensitively; no
  per-SP duplicates; time-varying→instance required/known; static→no non-static
  instance; kper range). Validation runs before the file is opened; the old
  from-scratch `NotImplementedError` is replaced (npets/active without defs →
  `ValueError`). Only ETSR is parameterized (Fortran limit); `expand_parameters`
  fallback unchanged. Touched `mfusgets.py`, `_usgt_parameters.py`; QRT/DRT/HFB/
  SGB/EVT untouched. 6 new tests (static / instances / netseg2-mixed / netsop2 /
  auto-npets authoring + a 13-case negatives test) + 1 repurposed
  (`_write_fails_explicitly` → `_write_npets_without_defs_fails`); preservation
  tests stay green. `-k mfusgets` **16**, focused **288**, exe **4**, combined
  **292** (ARM). See `USGT_STAGE4_14_ETS_PARAMETER_AUTHORING.md`. **This completes
  the parameter from-scratch authoring family (DRT/HFB/SGB/QRT list + ETS array).**
- **Stage 4.6C-D doc follow-up (executed, docs-only):** reconciled stale text
  that still implied ETS / from-scratch parameter authoring was unsupported now
  that Stage 4.6C-D ships it. Fixed current-state claims (`USGT_roadmap.md`
  parameter-axis ETS row "fails explicitly"; the `MfUsgEts` package-table row
  "preserving parameter syntax is not yet supported"; `USGT_PACKAGE_BACKLOG.md`
  ETS-parameters Status/Acceptance "documented `NotImplementedError`";
  `USGT_STAGE4_04_PARAMETERS_ETS.md` "Not promoted to Full because authoring is
  unsupported"; the `USGT_STAGE4_04_PARAMETERS.md` ETS bullet + family line;
  `USGT_STAGE4_09_FINAL_GAP_AUDIT.md` key-finding #4). Historical Stage 4.4A
  journal entries were kept as provenance with explicit *superseded by Stage
  4.6C-D* markers (`npets>0` without defs → `ValueError`, not
  `NotImplementedError`). `USGT_AGENT_BRIEF.md` / `USGT_STAGE3_COMPLETION_PLAN.md`
  are dated planning snapshots and were left as-is. No code/tests touched.
- **Stage 4.6D — LAK multi-lake + sill/connectivity (datasets 7/8) authoring
  (executed):** closes the Card-D gap "sill/connectivity + multi-lake systems
  round-trip but aren't authored from scratch". The writer already emitted
  datasets 7/8 (only when `ITMP>0`, matching `gwf2lak7u1.f` `GWF2LAK7U1RPU` —
  `ITMP<=0` skips datasets 5/6/7/8); what was missing was validation and
  from-scratch tests. Added `MfUsgLak._validate_sill_data` (called in `__init__`,
  before any file is opened): each `sill_data` system `([IC, lake1..lakeIC],
  [sill1..sill_{IC-1}])` is checked for `kper` range, the `ITMP>0` rule (else the
  sill would be silently dropped), `IC>=2` (`IC<=0` is the Fortran end-of-list
  sentinel), `IC==len(lakes)`, lake numbers **1-based** in `[1, NLAKES]` and
  unique per system, and `len(sillvt)==IC-1`. Rewrote the `sill_data` docstring
  (exact layout, 1-based/center-first convention, `ITMP>0` rule; the old text
  mislabeled `IC` as "number of sublakes" — it is the total lakes in the system).
  **Convention decision:** lake numbers stay 1-based (as `load` stores them and as
  `LKARR`/lake-IDs use everywhere); changing it would silently break the Ex8
  round-trip. Only `mfusglak.py` touched (no format change). 3 new tests (two
  multi-lake from-scratch round-trips — no-transport and classic `mcomp=1` — plus
  a 7-case negatives test); the Card-D tests and `Ex8_Lake` real-model
  round-trip/run stay green. `-k "mfusglak or Ex8"` **14**, focused **291**, exe
  **4**, combined **295** (ARM). LAK stays `✅ (intentionally not Full)` — the
  sill/multi-lake *authoring* gap is closed; remaining honest gaps are
  `TABLEINPUT` table contents (external), GAGE (separate package), and
  multi-lake-with-sill from-scratch *execution* (not exe-smoke-tested — manual
  tier; `Ex8_Lake` covers LAK execution). See
  `USGT_STAGE4_15_LAK_MULTILAKE_CONNECTIVITY.md`.
- **Stage 4.6E — DPT `A-W_ADSORBIM` immobile air-water adsorption (executed):**
  promotes `MfUsgDpt` from explicit-failure to from-scratch authoring + load +
  write for the **array-only** function-index branches: `IAREA_FNIM ∈ {1 (AMAX),
  4 (X2/X1/X0)}` × `IKAWI_FNIM ∈ {1, 2}` (Langmuir A/B per species). Fortran
  audit (`gwt2dptu1.f`, `dpt2aw_adsorb.f`): the option line carries
  `A-W_ADSORBIM IAREA_FNIM IKAWI_FNIM`; `AW_ADSORBIM1AL` only reads a zone
  map/scalars/area table for the tabular/scalar branches; `AW_ADSORBIM1RP1` reads
  the area arrays after the heat block; `AW_ADSORBIM1RP2` reads ALANG/BLANG per
  mobile species at the top of the species loop, before `ADSORBIM`. The chosen
  subset reads **only plain arrays** (no zone map/scalar/table), so I/O is exact
  and no later read shifts. `write_file`/`load` place the indices on the option
  line and the arrays in the matching RP1/RP2 positions; a shared
  `_check_aw_adsorbim_supported` rejects `IAREA_FNIM ∈ {2,3,5}` and `IKAWI_FNIM ∈
  {3,4}` (zone map + `ROG_SIGMA`/`SIGMA_RT` + tables) with a specific
  `NotImplementedError` on authoring **and** load (the latter before any array is
  read); `mcomp==0` → `ValueError`. Only `mfusgdpt.py` touched. **Review
  follow-up (hardening):** added `_normalize_species_arrays` (per-species
  `alangawim`/`blangawim`: scalar→broadcast, list len==mcomp, None/wrong length →
  `ValueError`, no raw `IndexError`/`TypeError`) and `_canon_int` (canonicalizes
  `iarea_fnim`/`ikawi_fnim`: int-valued floats/strings → int, bool/None/
  non-integral → `ValueError`, so the file shows `1 1` not `1.0`); `load` with
  `mcomp<=0` now raises `ValueError` at the option line before array reads. 5 new
  tests (two round-trips + a negatives test + 2 follow-up tests); `-k mfusgdpt`
  **5**, focused **296**, exe **4**, combined **300** (ARM). DPT stays ⚠️ Partial
  — scope unchanged, the scalar/tabular branches remain deferred. See
  `USGT_STAGE4_06_DPT_AW_ADSORBIM.md`.
- **Stage 4.6F-A — EVT `NPEVT` parameter preservation + authoring (executed):**
  closes the EVT NPEVT gap (a parameterized EVT used to load as expanded arrays
  and rewrite `NP=0`). `MfUsgEvt` now preserves `NPEVT>0` EVTR array parameters
  (load → write → reload) and authors them from scratch via the **same** machinery
  as ETS (`parameters={name: {parval, clusters | instances}}` + `evtr_parm`,
  `_resolve_parameters`/`_validate_active_params`); the one structural difference,
  audited in `gwf2evt8u1.f`, is the optional `PARAMETER NPEVT` line (item 1,
  `UPARARRAL` with `IN>0`) that precedes item 2 — ETS carries `NPETS` in item 2a.
  PTYP='EVT'; `INSTANCES` supported; `expand_parameters=True` keeps the legacy
  expanded `NPEVT=0` path. Reuses the shared array-parameter helpers in
  `_usgt_parameters.py` unchanged; `MfUsgEts` not modified; only `mfusgevt.py`
  touched. **Review follow-up (hardening):** `_check_evtr_parm` validates the
  `evtr_parm` structure up front (dict keyed by integer SP; values are lists of
  `(name, instance_or_None)` pairs — a string is not a record; non-empty name;
  instance str/None) so a malformed input fails with `ValueError` not
  `AttributeError`/tuple-unpack; `parameters={}` → "parameters is empty"; a
  malformed `PARAMETER` line on load → clear `ValueError` (`PARAMETER 0` still
  loads non-parametric). 6 new tests; `-k mfusgevt` **15**, focused **302**, exe
  **4**, combined **306** (ARM). EVT stays `✅ (intentionally not Full)` — the
  ETS-zonal time series (`ETS MXZNEVT`/`IZNEVT`) remains `NotImplementedError`
  (Stage 4.6F-B). See `USGT_STAGE4_EVT_FULLNESS.md`.
- **Stage 4.6F-B — EVT ETS zonal time-series (deferred, executed):** closes the
  last EVT gap with an honest decision. Fortran audit (`gwf2evt8u1.f`) shows
  `ETS MXZNEVT` is an **ATS-coupled dynamic execution mode**, not static array
  I/O: it requires adaptive time-stepping (the Fortran `STOP`s when `IATS==0`),
  reads an **external `IUETS` time-series** progressively during the run
  (`Tstart Tend Factor Ets(1..MXZNEVT)`), and with `IETSOPT=1` the time-series
  **supersedes** the EVTR array (EVTR recomputed each step as
  `etsevt(IZNEVT(n))*AREA*Factor`); a per-SP `INEVTZONES` flag (re)reads the
  `IZNEVT` zone array. Modeling it would require authoring an external
  time-series file *and* the ATS-coupled progressive read — outside FloPy's
  static EVT I/O — so it is **deferred**. The single generic `NotImplementedError`
  is replaced by specific per-branch failures (no partial parse): `__init__`
  (`mxetzones>0`) cites the full spec; `load` rejects `ETS MXZNEVT` on item 2
  before any stress-period parse; `load` rejects a per-SP `INEVTZONES` header.
  `NPEVT` and plain EVT are unaffected. Only `mfusgevt.py` touched. 1 new test
  (`test_mfusgevt_ets_zonal_deferred`); `-k mfusgevt` **16**, focused **303**,
  exe **4**, combined **307** (ARM). EVT stays `✅ (intentionally not Full)` for
  this one honest gap. Full spec: `USGT_STAGE4_16_EVT_ETS_ZONAL.md`.
- **Stage 4.7A — A5 list-parameter edge cases (deferred, executed):** closes the
  last gap-audit item — HFB `TRANSIENT_HFB`+`NPHFB>0` and parameter `INSTANCES`
  across the list-parameter packages (HFB/DRT/QRT/SGB). Fortran audit
  (`parutl7.f` `UPARLSTRP`/`UINSRP`/`UPARLSTSUB`; the four package readers) shows
  none is implementable execution-safe: HFB `INSTANCES` make USG-T `USTOP`
  ("INSTANCES ARE NOT SUPPORTED FOR HFB", `gwf2hfb7u1.f:135-137`);
  `TRANSIENT_HFB`+params re-process the definitions under `ITERP=1` → "Duplicate
  parameter name" abort (`parutl7.f:604-609`); DRT/QRT `INSTANCES` are
  structural-only (the recipient `NodDRT`/`NodQRT` lists are read outside the
  parameter RLIST and not copied on activation; QRT also scales `NumRT` not `Q`);
  SGB active/`INSTANCES` hit the `PARTYP='SGB'` vs `'G'` abort. So A5 is closed as
  **deferred/explicit-fail**: message-only changes strengthen each
  `NotImplementedError` to cite the exact Fortran line/abort (no behavior
  change), and the one missing negative test (HFB `INSTANCES` on load) was added
  on top of the five existing A5 negatives. `-k "mfusghfb or mfusgdrt or mfusgqrt
  or mfusgsgb"` **141**, focused **304**, exe **4**, combined **308** (ARM). No
  package label changes. **This closes the A1–A5 authoring-gap inventory.** See
  `USGT_STAGE4_17_A5_LIST_PARAM_EDGE_CASES.md`.
- **Stage 4.7B — OC/MDT executable verification (executed):** addresses the
  post-authoring exe-verification items. Fortran audit (`glo2basu1.f`
  `SGWF2BAS7I`; `gwt2mdtu1.for`). **OC `ATSA`** adaptive time-stepping is now
  exe-verified — a new `test_usgt_exe_oc_atsa_from_scratch` runs a transient model
  with `MfUsgOc(atsa=1)` under USG-T 2.7 and reaches the analytical linear
  gradient (the Fortran overrides `NSTP` and uses built-in
  `DELTAT`/`TMINAT`/`TMAXAT`/`TADJAT`/`TCUTAT`, so the OC file only needs the
  `ATSA` keyword). Documented **manual tier** (no brittle synthetic test): OC
  `FASTFORWARD`/`FASTFORWARDC`/`BOOTSTRAPPING` (read GWF/CLN/DDF heads or
  concentrations from an external prior-run file — a two-stage fixture), OC
  `SAVE IBOUND` (USG-T 2.7's solver rejects it; FloPy preserves + `check()`
  warns), and MDT `NTCOMP>MCOMP` chained decay (tailored BCT setup) +
  `SEPARATE_AI2`/`MULTIFILE_MD` per-component binary outputs; MDT *execution* is
  already covered by the three real Ex7 matrix-diffusion round-trip/run models.
  Only the exe test file + docs touched (no package code). exe **5**, combined
  **309**, focal `mfusgoc or mfusgmdt or usgt_exe` **25** (ARM). OC/MDT stay
  `✅ (intentionally not Full)`. See `USGT_STAGE4_18_EXE_VERIFICATION.md`.
- **Card 3 — DPT `A-W_ADSORBIM`:** original decision was **explicitly
  unsupported** (deferred). Fortran audit of `dpt2aw_adsorb.f` (`AW_ADSORBIM1AL`)
  shows the option triggers a cascade of conditional arrays (zone map, tabular
  area functions, Langmuir isotherm arrays); too large and rare to model in v1.
  `MfUsgDpt.load` raised `NotImplementedError` at the option line before any
  extra read. → **Superseded by Stage 4.6E** (the array-only branches
  `IAREA_FNIM ∈ {1,4}` × `IKAWI_FNIM ∈ {1,2}` are now authored/loaded/written;
  only the scalar/tabular branches stay `NotImplementedError`). Spec in roadmap
  Gap §6 / `USGT_STAGE4_06_DPT_AW_ADSORBIM.md`.
- **Card 4 — TIB:** decision is **keep raw/text round-trip for v1** (no semantic
  constructor). Fortran grammar (`GWF2TIB1RP`: `NIB0/NIB1/NIBM1
  [NICB0/NICB1/NICBM1]` + `U1DINT` node lists + node/head + transport blocks)
  recorded in the backlog. The raw round-trip preserves multi-node `U1DINT`
  continuation lines (tested) and round-trips Model A bit-for-bit; semantic
  authoring deferred until a target model needs it. → **Superseded by Stage 4.1**
  (semantic authoring + `parse=True` load now implemented; raw round-trip kept as
  the `load` default).
- **Card 5 — LAK → executed as Stage 4 LAK Fullness Card D; decision is still
  keep `✅` not Full.** From-scratch authoring is now real and tested for the main
  branches (no-transport, classic transport `CPPT`/`CRNF`, `TRANSPORTBOUNDARY`
  with MCOMP>1, `TABLEINPUT`), and six authoring bugs were fixed: `conc_data`
  mis-assignment (`{0: sill_data}` → `{0: conc_data}`); `write_file` crash when
  `flux_data` is None (now required); `conc_data` accessed when `mcomp==0`;
  `TRANSPORTBOUNDARY` dataset-9b written per-component instead of one
  `CLAKE(1:NSOL)` line per lake; load stored conc as strings (now float); and the
  `transportboundary` flag not being synced to the header keyword (so the file
  used the boundary layout without the keyword and would not reload). Added
  validation (flux_data required; TRANSPORTBOUNDARY needs transport; clake
  nlakes×mcomp; transport needs conc_data). `Ex8_Lake` real-model round-trip/run
  kept. Stays `✅` not Full — gaps: sill/connectivity (ds 7/8) + multi-lake
  systems round-trip but aren't authored from scratch; TABLEINPUT bathymetry
  table contents are external; GAGE coupling separate. **(Superseded by Stage
  4.6D: sill/connectivity + multi-lake are now authored from scratch and
  validated; the remaining gaps are TABLEINPUT contents, GAGE, and
  multi-lake-with-sill from-scratch execution.)** See
  `USGT_STAGE4_LAK_FULLNESS.md`. **Review follow-up:** hardened three authoring
  inputs that `__init__` accepted but `write_file()` then crashed on with a raw
  `IndexError`/`KeyError`/`TypeError` — TABLEINPUT now requires exactly one
  `tab_file`/`tab_unit` per lake; `conc_data` is validated per written period
  (every `(lake, component)` present; classic 2 values for `WTHDRW>=0` / 3 for
  `WTHDRW<0`; TRANSPORTBOUNDARY a single value); `flux_data` requires one
  dataset-9a entry per lake — all clear `ValueError`s. `-k mfusglak` 10 passed
  (5 original + 5 follow-up).
- **Card 6 — base-class compatibility (SFR/STR/GAGE/FHB/SUB/SWT):** all six
  classified **Compatibility-only** in the roadmap (base MODFLOW-2005 classes;
  CLN is the project's coupling). Usage scan: **FHB and GAGE** appear in the Ex8
  lake model (load via base, round-trip exercised), and **SFR** appears in the
  `freyberg_usg` DISU model (loaded/written/run via base in `test_usg.py`).
  *(Refined by Stage 4.6A, below — the "SFR/STR/SUB/SWT used by no target model"
  wording was wrong for SFR: `freyberg_usg` uses DISU+SFR. SFR is kept on the
  base class; SUB/SWT, which no model uses, are guarded. STR was guarded by
  Stage 4.6A and returned to the base class in Stage 5.SMOKE: the
  `usg_rch_evt_str` example is a DISU model with STR.)*
- **Card 7 — QRT/DRT recipient `U1DINT` controls:** the Fortran `U1DINT`
  technically accepts `EXTERNAL`/`OPEN/CLOSE` for recipient-node lists, but
  these are short inline blocks in practice. Decision: support `INTERNAL` and
  `CONSTANT` (both tested — a CONSTANT spreading list expands to the repeated
  node); keep `EXTERNAL`/`OPEN/CLOSE` recipient lists as a documented
  `NotImplementedError` (rare-within-rare). Main-list controls
  (`SFAC`/`OPEN-CLOSE`/`EXTERNAL`) remain fully handled by `_usgt_list`.
- **Card 8 — plain-`✅` hardening:** promoted to `✅ Full` (authoring +
  round-trip + Fortran-verified): **CLN** (PROCESSCCF/ISHAPE/GENERAL_SEC),
  **DPF** (FRAHK/IUZONTABIM/SC2IM/immobile Richards), **DIS**/**DISU**
  (foundational; `free_format_npl` is left unset on load and its formatting is
  covered by `test_usg.py` and `test_usgt_free_format_npl.py`), and **PCB** (new node/iSpec/conc authoring + round-trip
  test). Kept honest `✅` (not Full) with strengthened coverage/notes:
  **OC** (new `ATSA` authoring round-trip; `BOOTSTRAPPING` parsed on load),
  **EVT** (new transport `IETFACTOR`/`ETFACTOR` authoring test), and **MDT**
  (round-trip validated via the three Ex7 Matrix-Diffusion real models; field
  order not yet independently Fortran-audited).
- **Card 9 — executable end-to-end validation:** new opt-in suite
  `autotest/test_usg_transport_exe.py`, gated by `@requires_exe` on the
  `USGT_EXE` environment variable (default `mfusg_gsi`), so it skips cleanly
  when the executable is absent and is excluded from the default focused
  command. It authors models **from scratch**, runs them under USG-T 2.7, and
  checks outputs: a 1-D CHD flow model reproduces the analytical head gradient
  `[8, 6.5, 5, 3.5, 2]` with a closed `.list` budget (note: `linmeth=1`/PCGU —
  the default `linmeth=2`/XMD does not converge this trivial system), and a
  BCT+PCB transport model runs, emits a `.con`, and closes the species-isolated
  mass budget (`MfusgTransportListBudget`). The real-model `Ex1..Ex9` run tests
  (incl. Ex7 multi-species) share the **same** `USGT_EXE` contract (Stage 3
  follow-up), so the whole executable tier is selected by one env var.
- **Card 10 — upstream infrastructure track:** wrote `USGT_UPSTREAM_INFRA.md`.
  Verified the current reality (`get-modflow` installs `MODFLOW-ORG/executables`
  bundles; USG-Transport `mfusg_gsi` is a separate GSI build not in any
  FloPy-installable distribution; `@requires_exe` resolves a name on PATH or an
  absolute path). Proposes
  the path to satisfy the Nov-2024 criteria: a tagged USG-T source release with
  its own build CI + smoke tests, executable autotests living with that source,
  and only then an *optional* FloPy dependency via `USGT_EXE`/`get-modflow`.
  Execution is outside this fork.

All ten Stage 3 cards are complete; see `USGT_STAGE3_COMPLETION_PLAN.md`.

### Phase 2 hardening (2026-05-30)

Post-implementation critical review (`USGT_PHASE2_REVIEW.md`) found five
correctness/robustness gaps in the Priority-1 work; all are closed with
regression tests that fail before the fix and pass after. A follow-up
re-review (`USGT_PHASE2_REREVIEW.md`) added a polish pass — quote-aware
`OPEN/CLOSE` filenames (incl. single-quoted names with spaces) in
`_usgt_list`, positive `EXTERNAL` tests via `ext_unit_dict` for SGB/QRT/DRT,
a DRT omitted-recipient zero test, and review-doc cleanup. Suite:
`autotest/test_usg_transport.py` → **95 passed**.

| File | Fix |
|---|---|
| `flopy/mfusg/mfusgdrt.py` | `MfUsgDrt` is unstructured-only: structured construction raises `NotImplementedError` (use `ModflowDrt`); the dead structured `write_file` delegation was removed; structured `load` still delegates to `ModflowDrt.load`. (Previously structured authoring crashed with `AttributeError`.) |
| `flopy/mfusg/_usgt_list.py` (new) | Shared reader `begin_list_block` for the SGB/QRT/DRT main lists: consumes `SFAC` (scales Q for QRT, COND for DRT; inert on SGB gradient per Fortran ISCLOC), `OPEN/CLOSE`, and `EXTERNAL` (via `ext_unit_dict`) before row parsing; unresolved `EXTERNAL` raises `NotImplementedError`. Writes emit expanded inline rows (`Expanded valid write`). (Previously a leading `SFAC` raised a raw `ValueError`.) |
| `flopy/mfusg/mfusgbas.py` | `IHM` now takes an optional `IUIHM`: bare `IHM` or `IHM <option>` → `iuihm=0`; `IHM <int>` → that unit. (Previously a bare `IHM` raised `IndexError`.) |
| `flopy/mfusg/mfusgqrt.py`, `mfusgdrt.py` | `write_file` validates `recipient_nodes` against the stress list when `RETURNFLOW` is active: exactly one recipient list per record (omitted ⇒ all-zero); a length mismatch raises `ValueError` instead of silently dropping/shifting return-flow metadata. |
| `flopy/mfusg/_tabrich.py` | `node_count` falls back to DIS grid dimensions for `structured=False` models without a DISU package, and raises a clear `ValueError` if neither DISU nor DIS is present (was an opaque `AttributeError`). |

Status impact: SGB/QRT/DRT list-control *input* is classified
`Expanded valid write` (controls are read and expanded to inline rows on
output). The from-scratch authoring paths remain `Full semantic`.

### USG-T 2.7 Priority-1 packages (2026-05-30)

The four highest-value coverage gaps against the USG-T 2.7 Fortran source are
now closed (parser + writer + from-scratch authoring tests + round-trip tests,
all in `autotest/test_usg_transport.py`):

| Package | File | What it does |
|---|---|---|
| `MfUsgSgb` | `flopy/mfusg/mfusgsgb.py` | **New.** Specified Gradient Boundary (`glo2sgbu1.f`). Node-based `(node, gradient)` list, AUX transport concentrations, `ITMP/-1` reuse. Registered as `"sgb"`, so `MfUsg.load()` no longer silently skips SGB. `NPSGB>0` parameter *definitions* preserve + from-scratch definition authoring (Stage 4.6C-B); active SGB params (per-SP `NP>0`/`active_params`/`INSTANCES`) fail explicitly — the USG-T 2.7 `PARTYP='SGB'` vs `'G'` Fortran type conflict aborts the run. |
| `MfUsgQrt` | `flopy/mfusg/mfusgqrt.py` | **New.** Sink with Return Flow (`gwf2QRT8u.f`). Per-sink `(node, q, rfprop)` plus variable-length recipient-node lists (`NodQRT` via `U1DINT`), `CHANGEC`/`IQCHNGTYP` transport, AUX, reuse. `AUTOFLOWREDUCE` preserved; `NPQRT>0` structurally preserved (Stage 4.4E); inline `TRANSIENTQ` supported (Stage 4.5A); recipient `U1DINT` `EXTERNAL`/`OPEN-CLOSE` read + expanded inline on write (Stage 4.5B). from-scratch `NPQRT>0` parameter authoring supported (Stage 4.6C-C, structural-only — an activated parameter is not execution-guaranteed). `TRANSIENTQ`+`NPQRT>0`, external-unit `TRANSIENTQ`, unresolvable `EXTERNAL` recipients, and parameter `INSTANCES` fail explicitly. Registered as `"qrt"`. |
| `MfUsgDrt` | `flopy/mfusg/mfusgdrt.py` | **New** (replaces base `ModflowDrt` in the registry). DRT8 (`gwf2drt8u.f`): EL+COND, `RETURNFLOW` single recipient (`NR>0`) or `SPREAD` multi-node (`NR<0`, `U1DINT` block), `CHANGEC`/`IDCHNGTYP` transport, AUX, reuse. The spreading `U1DINT` block reads `EXTERNAL`/`OPEN-CLOSE` + expanded inline on write (Stage 4.5B). `NPDRT>0` list parameters preserved (Stage 4.4D); structured grids delegate to base `ModflowDrt`. |
| `MfUsgBcf` / `MfUsgLpf` TABRICH | `flopy/mfusg/mfusgbcf.py`, `mfusglpf.py`, `_tabrich.py` | TABRICH items 1c (`IUZONTAB` zone map) and 1d (`RETCRVS`, shape `(nuzones, nutabrows, 3)` = capillary head / saturation / relative permeability) are now authored/loaded/written via a shared helper. For LPF the per-layer Richards arrays are skipped under TABRICH (matching `ITABRICH/=0`) and a token-index/`int` parse bug was fixed. Incomplete TABRICH writes fail explicitly. |

Shared helpers: `flopy/mfusg/_usgt_returnflow.py` (DRT/QRT recipient-node
`U1DINT` lists) and `flopy/mfusg/_tabrich.py` (BCF/LPF 1c/1d).

### Priority-2 closeout (2026-05-30)

| File | What changed |
|---|---|
| `flopy/mfusg/mfusgbas.py` | `RICHARDS_HP` (Richards mode with pressure-head initial values; implies effective Richards mode for BCF/LPF) and `IHM [IUIHM]` (integrated-hydrologic-model coupling flag + debug unit) are now authored/loaded/written. The option-line cleaner keeps `_` so `RICHARDS_HP` is one token. Gap §1 resolved. |
| `flopy/mfusg/mfusgdpt.py` | `MfUsgDpt.load` raises `NotImplementedError` for the immobile air-water adsorption option `A-W_ADSORBIM` instead of silently shifting subsequent reads. Gap §6. |
| `autotest/test_usg_transport.py` | Added authoring tests for BAS `RICHARDS_HP`/`IHM`, ETS `NETSOP=2` and `IESFACTOR`, explicit-failure tests for HFB `NPHFB>0` (load) and DPT `A-W_ADSORBIM` (load). ETS `npets>0`, HFB transient `IHFBRD=>0/0/-1`, and TIB multi-node `U1DINT` raw round-trip were already covered. |

ETS, HFB, and DPT remain classified Partial on purpose: parameter-syntax
preservation (ETS), parameterized barriers (HFB `NPHFB>0`), and the DPT
air-water adsorption sub-mode are intentionally out of scope and fail
explicitly rather than producing incomplete or mis-parsed files.

### Priority-3/4/5 review (2026-05-30)

- **BCT / DDF from-scratch authoring tests** added (previously these were only
  exercised through real-model round-trips): minimal BCT (1 species, IDISP=1),
  BCT IDISP=2 (full dispersion tensor), BCT multi-species (MCOMP=2), and a DDF
  NONLINEAR density-table round-trip. This justifies their `✅ Full` status.
- **CHD/RIV/GHB/DRN, WEL, CLN, DPF, TVM** already carry from-scratch authoring
  and/or round-trip tests; reviewed and left as-is.
- **Scope decisions (Priority 4):** `GSF` text round-trip + `to_grid()` is
  sufficient (tested). `LAK` now carries from-scratch `TABLEINPUT` /
  `TRANSPORTBOUNDARY` / classic-transport authoring + round-trip tests (Stage 4
  Card D; six bugs fixed) plus the `Ex8_Lake` round-trip, but stays `✅` not Full
  (TABLEINPUT table contents and GAGE remain out of scope; **sill/connectivity +
  multi-lake authoring is now done and validated — Stage 4.6D**). `SFR/STR/GAGE/FHB/SUB/SWT` are **compatibility** base
  MODFLOW-2005 classes; CLN is the preferred coupling. (Refined by Stage 4.6A and
  Stage 5.SMOKE: SUB/SWT guarded on unstructured `MfUsg`; STR and SFR on their
  base classes — SFR DISU-validated via `freyberg_usg`, STR with the free-format
  DISU example `usg_rch_evt_str`; FHB/GAGE retained via Ex8.)
- **Post-processing (Priority 5):** `MfusgTransportListBudget` old/new format
  and multi-species isolation are tested. Real-model run-validation stays a
  manual, out-of-CI tier (see the Validation section below); the `Ex*`
  load+write round-trips are the in-CI real-model regression.

### Round-trip fixes (original five)

| Branch | What it does |
|---|---|
| `usgt/rch-transport-fix` | In `MfUsgRch.write_file`, `"# Stress period {kper + 1}"` becomes an f-string so the comment substitutes per SP, and `INRECH` is followed by `INIRCH` only when `NRCHOP == 2` (matching the read path). Both details were harmless at runtime but left the written RCH file not round-trippable. |
| `usgt/cln-load-none-unit` | In `MfUsgCln.__init__`, treat `None` entries in `unitnumber` as 0 instead of calling `int(None)`. This comes up when a CLN-declared output unit is not declared in the NAM's `ext_unit_dict`. |
| `usgt/tib-package` | Adds a new `MfUsgTib` class for the Transient Ibound package. **Stage 4.1: semantic** `stress_period_data` authoring (flow `NIB0/NIB1/NIBM1` + transport `NICB0/NICB1/NICBM1` blocks) and a `parse=True` loader, on top of the byte-exact raw round-trip that remains the `load` default (and the `parse=True` fallback for `EXTERNAL`/`OPEN-CLOSE` `U1DINT`). |
| `usgt/bas-preserve-unstructured` | `MfUsgBas.write_file` re-emits the `UNSTRUCTURED` keyword when `parent.structured is False`. The load side already reads the token; adding it to write closes the round-trip. |
| `usgt/nam-rebase-output-paths` | `BaseModel._reset_external` stores the basename of output files on `change_model_ws`, and `Modflow.write_name_file` preserves subdirectories for external input files. Previously the NAM writer also reduced inputs to basenames, breaking valid `DATA` paths in subfolders. |

### New packages and utilities

| What | File | What it does |
|---|---|---|
| `MfUsgChd` | `flopy/mfusg/mfusgchd.py` | CHD package for unstructured USG-T grids. Node-based (replaces k/i/j), supports AUX concentration variables. Internal `node` values are 0-based and file I/O is 1-based. Full `load` and `write_file` for the USG-T format (`NACT    Stress Period N` headers, `-1` reuse). |
| `MfUsgRiv` | `flopy/mfusg/mfusgriv.py` | RIV package for unstructured USG-T grids. Internal `node` values are 0-based and file I/O is 1-based. Supports AUX concentration. G02: the DISU header writes IRIVCB from `ipakcb` (not `irdflag`) and load keeps it with its CBC output entry; `irdflag` is ignored (warning when it differs from `ipakcb`); values after node, stage, cond, rbot and the declared AUX values are not read by USG-T and are ignored on load with a warning; AUX values are written in declaration order; an `irch` field not declared as AUX is rejected before writing, while a declared `AUX IRCH`/`AUXILIARY IRCH` (any case, whole-token match) is kept like any AUX variable and is not declared automatically. |
| `MfUsgEts` | `flopy/mfusg/mfusgets.py` | Segmented Evapotranspiration (ETS) package for USG-T 2.7. Supports `NETSEG > 1` with per-SP `PXDP`/`PETM` segment arrays and the `IESFACTOR` transport flag. ETSR array parameters are **preserved** (load → write → reload with `NPETS>0`, defs, per-SP activation records, `INSTANCES`; Stage 4.4A) **and authored from scratch** (`parameters=`/`evtr_parm=`, auto `NPETS`/`nclu`, validated before opening; Stage 4.6C-D). Opt-in `expand_parameters=True` keeps the legacy expanded `NPETS=0` write; `npets>0` without defs raises `ValueError`. Only ETSR is parameterizable (Fortran limit). |
| `MfUsgGhb` | `flopy/mfusg/mfusgghb.py` | GHB package for unstructured USG-T grids. Internal `node` values are 0-based and file I/O is 1-based. Supports AUX concentration variables, stores `ipakcb` (CBC unit). Full `load` and `write_file`. Load registry now maps `"ghb"` to `MfUsgGhb`. |
| `MfUsgDrn` | `flopy/mfusg/mfusgdrn.py` | DRN package for unstructured USG-T grids. Same pattern as GHB: internal `node` values are 0-based, file I/O is 1-based, AUX support, `ipakcb`. Full `load` and `write_file`. Load registry maps `"drn"` to `MfUsgDrn`. |
| `MfUsgTvm` | `flopy/mfusg/mfusgtvm.py` | TVM2 (Time-Variant Materials) package. Semantic implementation: global interpolation controls plus nper+1 stress-period boundary records, with 0-based internal nodes and 1-based file I/O. Missing boundaries emit all-zero headers on write. |
| `MfUsgGsf` | `flopy/mfusg/mfusgsf.py` | Grid Specification File wrapper. Text round-trip (stores raw lines). `to_grid()` delegates to `UnstructuredGrid.from_gridspec()` for full geometric parsing. Load registry maps `"gsf"` to `MfUsgGsf`. |
| `MfusgTransportListBudget` | `flopy/utils/mflistfile.py` | Reads transport species budget from a USG-T listing file for a single species. Handles both **old** USG-T format (transport blocks use `VOLUMETRIC BUDGET`, same keyword as flow) and **new** format (transport blocks use `MASS BUDGET`). Instantiate once per species: `MfusgTransportListBudget("model.lst", species=2)`. Returns the same recarrays / DataFrames as `MfusgListBudget`. |

Authoring note: semantic packages are expected to support direct construction
from Python/numpy inputs, not only `load()` + `write_file()` round-trips. The
USG-T boundary package tests now include from-scratch CHD/RIV/GHB/DRN creation
with 0-based internal nodes and 1-based file output.

### Authoring-focused fixes (2026-05-29)

| File | Fix |
|---|---|
| `flopy/mfusg/mfusgbas.py` | `MfUsgBas.load` now preserves the `UNSTRUCTURED` option on the constructed package. Programmatic tests cover write/load of `PRINTFV`, `CONVERGE`, `UNSTRUCTURED`, `FREE`, `PRINTTIME`, `SHOWPROGRESS`, `RICHARDS`, `DPIN`, `DPOUT`, `DPIO`, `SY-ALL`, and `STOPERROR`. |
| `flopy/mfusg/mfusgwel.py` | `options=None` is normalized before AUX auto-registration, so programmatic WEL authoring with AUX fields no longer crashes. Tests cover WEL rates assigned to GWF and CLN nodes, `ITMP NP ITMPCLN` headers, AUX concentrations, and 0-based internal node storage after reload. CLN connectivity stays in the CLN package. |
| `flopy/mfusg/mfusgcln.py`, `flopy/mfusg/cln_dtypes.py` | CLN now supports direct authoring and reload of `PROCESSCCF`/`ICLNGWCB`, `GENERAL_SEC`, and the 9-field `ISHAPE` node-property format used by rectangular/general conduit shapes. |
| `flopy/mfusg/mfusgdpf.py` | DPF now sets `model.idpf=1` when constructed programmatically, writes/loads optional `FRAHK`, supports `IUZONTABIM` for TABRICH models, writes `SC2IM` only for convertible layers, and supports immobile Richards arrays (`alphaIM`, `betaIM`, `srIM`, `brookIM`, optional `bPIM`). |

### Density-coupled round-trip fixes (2026-05-19)

Four bugs found during round-trip testing against a real-world Vistas-generated
density-coupled USG-T 2.7 model (BCT IDISP=2, DDF, 1382 stress periods):

| File | Fix |
|---|---|
| `flopy/mfusg/mfusgddf.py` | `ithickav` default: `default_val=1` → `default_val=0`. USG-T treats the absent ITHICKAV field as 0 (arithmetic averaging). Loading it as 1 changed transmissivity in the density layer and caused transport divergence. |
| `flopy/mfusg/mfusgchd.py` | `shead`/`ehead` dtype: `np.float32` → `np.float64`. Float32 round-trip loss (~0.04 mm per CHD node) accumulated over 469 density-coupled SPs into concentration differences that marginally failed outer-loop convergence (ΔC > CICLOSE=1e-8). |
| `flopy/mfusg/mfusgriv.py` | `stage` dtype: `np.float32` → `np.float64`, same reason. |
| `flopy/mfusg/mfusgbas.py` | `CONVERGE` option: (1) `converge=converge` was missing from the `cls(...)` call in `load`, so `self.converge` was always `False`; (2) `write_file` never emitted `CONVERGE` even when `self.converge=True`. The `CONVERGE` keyword in BAS6 tells USG-T to use the coupled flow–transport convergence criterion in the outer nonlinear loop — without it the model failed to accept time step 2 of the first pumping stress period after 250 iterations. |

### Minor fixes

| File | Fix |
|---|---|
| `flopy/mfusg/mfusgbct.py` | Removed a stray `print()` left from development. Fixed file-handle management in `write_file`: the file is now closed only when opened internally (`close_on_exit` flag), so callers that pass an open handle are not surprised. `ICBUND` now loads as `np.int32`, so round-trip writes integer constants instead of `1.000000E+00` values that USG-T rejects. |

### Fortran source audit, new implementations, and bug fixes (2026-05-20)

All packages cross-referenced against the USG-Transport 2.7.0 Fortran source code
(`USGT_V_2-7-0_Source_Code/`). See `USGT_roadmap.md` for the full coverage table.

#### New: `MfUsgHfb` — HFB with TRANSIENT_HFB support

| File | What it does |
|---|---|
| `flopy/mfusg/mfusghfb.py` | HFB6 (Hydraulic Flow Barrier) implementation for unstructured USG-T grids. Extends `ModflowHfb` with: (a) node-based `(node1, node2, hydchr)` unstructured format, (b) `TRANSIENT_HFB` keyword and the Fortran `IHFBRD` reuse/read flag semantics. Non-parametric static and transient HFB load/write are semantic; parameterized HFB (`NPHFB > 0`) now fails explicitly until preservation/expansion is implemented. |

#### New: `MfUsgTvm` — TVM2 full semantic implementation

`mfusgtvm.py` was rewritten from a verbatim text round-tripper into a complete
semantic implementation verified against `tvmu2.f`:

- Parameters: `itvmprint`, `tvmlogbasehk/vka/ss/sy`, `tvmddftr`, `tvmlogbasepor`
- `stress_period_data`: `dict[int, dict[str, np.recarray]]` — boundary index 0..nper,
  properties `hk/vka/ss/sy/ddftr/por`, nodes 0-based
- Transport-aware: with BCT → 7 global + 6 SP fields; without BCT → 6 + 5 fields
- nper+1 boundary blocks confirmed against `TVMU2AR` + `TVMU2RP` call structure
- Fortran fixed-format `(I10,F10.0)` per record confirmed
- 20 autotests in `autotest_local/test_mfusg_tvm.py` (all pass)

#### LPF Richards fix

| File | Fix |
|---|---|
| `flopy/mfusg/mfusglpf.py` | `Util2d.__eq__` returns `False` for any non-`Util2d` argument, so `if self.laytyp == 5:` was always `False`. This silently disabled Richards-equation array initialization (ALPHA/BETA/SR/BROOK) for any model with LAYTYP=5, even though the load path read them correctly. Fixed: replaced with `np.any(self.laytyp.array == 5)`. |

#### Bugs found in Fortran source audit — all fixed

| File | Bug | Severity | Fortran reference |
|---|---|---|---|
| `mfusgrch.py:396` | `t.index("INIZNRCH")` — `INIZNRCH` is an internal Fortran variable, not the file keyword. Raises `ValueError` on any model using RTS recharge zones. | **Critical** | `gwf2rch8u1.f` keyword is `INRCHZONES` |
| `mfusgdpt.py:355,507` | DLIM written/loaded when only `idpf` is True. Fortran requires `IDPF≠0 AND IDISPIM≠0`. Models with `idpf=1, idispim=0` wrote an extra array, shifting all subsequent reads. | High | `gwt2dptu1.f` line 281: `IF(IDPF.NE.0.AND.IDISPIM.NE.0)THEN` |
| `mfusgddf.py` | ISHARP (sharp-interface model flag) missing entirely from `__init__`, `write_file`, and `load`. ISHARP is the 6th numeric field after IMPHDD. Loading any file with ISHARP≠0 silently lost the flag; round-trip discarded it. | High | `density.f` line 64: `CALL URWORD(...,ISHARP,...)` |
| `mfusgdpf.py:191` | `f_obj` unbound `NameError` when `write_file(f=<open handle>)` called directly. The `else: f_obj = f` branch was missing. | Low | — |

### SMS IMS line, numeric OC without ATS, SFR 4g, fixed format, double precision

- `MfUsgSms`: the IMS solver line of LINMETH 5 (USG-T 2.8.1) is written and
  loaded; LINMETH 1 and 2 and the presets are written as before.
- `MfUsgOc`: numeric `FASTFORWARD`/`FASTFORWARDC` without ATS load and write
  as USG-T reads them. The numeric OC tests compare the budget lines USG-T
  prints (`IN STRESS PERIOD`); before, they compared empty lists.
- `MfUsgSfr` (new, registered for `SFR` in `MfUsg`): `ModflowSfr2` plus data
  set 4g with BCT; without BCT, the base class.
- Fixed format: BCT items 1a and 1b, the CHD, DRN, GHB and RIV lists of DISU
  models, TIB, TVM and PCB by columns. Fixed-format PCB also on structured
  grids (behaviour change, same values).
- Double precision: TOP/BOT of DIS and DISU, CONC/IMCONC of BCT with DPIN,
  CONCIM of DPT with DPIN or DPIO, and the heat line of BCT item 1. Arrays
  given as float32 are written as before.
- `autotest/test_usgt_examples_rewrite.py`: the USG-T examples rewritten by
  FloPy against the original runs.
- Limits: see Gap §15 of `USGT_roadmap.md`.

### DPT output units, A-W_ADSORB in BCT and decay option 4 rates

- `MfUsgDpt` registers IPAKCB and IDPTCON as model outputs when built or
  loaded (`<model>.cbc`, `<model>.cim` by default; the name-file entry and
  its file type are kept on load). Behaviour change: a model built in memory
  no longer leaves the IDPTCON output to the engine default `fort.NN`.
- `write_file` rejects, before the file is opened: A-W_ADSORBIM without
  A-W_ADSORB in BCT (`NotImplementedError`); a decay option 4 rate that
  USG-T 2.8.1 reads and does not apply and is not 0 (`NotImplementedError`;
  behaviour change, it was written before); an IDPTCON equal to the unit of
  a package or of the listing file, and an IDPTCON output registered with
  another file type than the one USG-T writes (`ValueError`; both skipped
  with BCT MULTIFILE).
- `filenames` takes the package, the IPAKCB file and the IDPTCON file.
- `autotest/test_usgt_dpt_units.py` (new); `Ex4_Dual_Domain` added to
  `autotest/test_usgt_examples_rewrite.py`.
- Limits: see Gap §16 of `USGT_roadmap.md`.

### ICT check in BCT

- `MfUsgBct.write_file` rejects, before the file is opened, ICT = 1
  (`NotImplementedError`: USG-T 2.8.1 and 2.7.0 stop while reading BCT)
  and values other than 0 and 1 (`ValueError`: USG-T runs unfinished
  total concentration branches that ignore porosity, adsorption and
  decay, with and without DPT). Behaviour change, also against the
  official FloPy: the file was written before. Construction and load
  accept any value.
- `autotest/test_usgt_bct_ict.py` (new).
- Limits: see the total concentration paragraph of Gap §16 of
  `USGT_roadmap.md`.

### Numeric OC with ATS records: transport, CLN, DPF and fixed format

- `MfUsgOc.load` converts numeric OC with ATS records to words also with
  transport (ISPCFL and the concentration columns of IOFLG), CLN, DPF, in
  fixed format `(5F10.3,4I10)` and with FASTFORWARD(C) and NPTIMES. These
  used to raise `NotImplementedError`. Run with USG-T 2.8.1 and 2.7.0.
- New rejections where USG-T reads the file (limits of FloPy): a
  fixed-format ATS value that is not exact in single precision (0.1 and
  1.0E-5), ITRNSP 2 or 4 without SAVE HEAD in any period, a record NPTIMES
  other than the one of the first line with FASTFORWARD(C) or ITRNSP 2,
  BOOTSTRAPPING with DPF or DPT, and short or unusual flag lines with
  transport in free format.
- `autotest/test_usgt_oc_numeric_write.py` (new); the tests of the retired
  rejections leave `test_usgt_oc_numeric.py` and `test_usg_transport.py`.
- Limits: see Gap §13 of `USGT_roadmap.md`.

## Install

FloPy (the Python package) is installed from the fork. Executables such as
MODFLOW-USG Transport and Triangle are not part of it and must be obtained
separately.

```bash
conda create -n usgt -y python=3.12 numpy pandas matplotlib jupyter shapely
conda activate usgt
pip install "flopy @ git+https://github.com/roh-sgm/flopy.git@<FULL_COMMIT_SHA>"
```

Replace `<FULL_COMMIT_SHA>` with the full 40-character SHA of a published
commit of the fork; a branch name moves and does not fix the revision. For
development, clone the fork, check out that commit and run `pip install -e .`.

This is a minimal environment, not a complete one for every test or
example. Optional Python packages include `scipy` (needed by `VoronoiGrid`),
and `modflow-devtools`, `pytest`, `flaky` and `syrupy<5` to run the tests.
External executables: Triangle (Voronoi meshes) and USG-T; the USG-T
executable tests read its path from `USGT_EXE` and are skipped without it.

To identify the installed revision of a VCS install, read `commit_id` in
`direct_url.json`, when pip recorded it:

```bash
python -c "import importlib.metadata as m; print(m.distribution('flopy').read_text('direct_url.json'))"
```

For an editable install, record `git rev-parse HEAD` together with
`git status --porcelain` in the clone: a checkout with local changes is not
the same as that commit. `flopy.__version__` does not identify the fork
revision.

## Quick check

```python
import flopy
print(flopy.__version__)                              # 3.11.0.dev0 (or newer)
print('MfUsgTib' in dir(flopy.mfusg))                # True
print('MfUsgChd' in dir(flopy.mfusg))                # True
print('MfUsgRiv' in dir(flopy.mfusg))                # True
print('MfUsgGhb' in dir(flopy.mfusg))                # True
print('MfUsgDrn' in dir(flopy.mfusg))                # True
print('MfUsgTvm' in dir(flopy.mfusg))                # True
print('MfUsgGsf' in dir(flopy.mfusg))                # True
print('MfUsgEts' in dir(flopy.mfusg))                # True
print('MfusgTransportListBudget' in dir(flopy.utils)) # True

# Multi-species transport budget reader
from flopy.utils import MfusgTransportListBudget
lst_s1 = MfusgTransportListBudget("model.lst", species=1)
lst_s2 = MfusgTransportListBudget("model.lst", species=2)
inc, cum = lst_s1.get_budget()
df_inc, df_cum = lst_s2.get_dataframes(start_datetime="2000-01-01")
```

The checks in this file cover the USG-T packages and utilities it describes;
it makes no claim about other flopy modules. For the full set of
differences from upstream, compare the fork commit with the upstream commit
it is based on (`git merge-base`).

## Validation

Exercised end-to-end against two real-world unstructured USG-T models built
with Groundwater Vistas, using their Vistas-generated input packages as the
reference:

**Model A — BCT + CLN + TIB transport** (≈ 112 k nodes, 493 stress periods, USG-T 1.8):
FloPy-rewritten input produces a listing file matching the reference bit-for-bit on every
budget column — flow and transport (`max|diff| = 0`, 20 flow + 16 mass components).
Wall-clock runtime equivalent to the reference.

**Model B — BCT IDISP=2 + DDF density-coupled transport** (≈ 19 k nodes, 1382 stress periods,
4322 time steps, USG-T 2.7 ARM):

| Output | Time steps | Max difference |
|--------|-----------|----------------|
| LST budget | 4322 / 4322 ✓ | 0.000e+00 |
| HDS heads | 4322 / 4322 ✓ | 0.000e+00 m |
| CON concentrations | 4322 / 4322 ✓ | 0.000e+00 |
| CBB (7 record types) | 4322 / 4322 ✓ | 0.000e+00 |

**Both models: bit-for-bit identical to the Vistas reference on all outputs.**

Tested binaries:
- USG-T 2.7.0 (ARM) — Model B full validation
- USG-T 1.8 (ARM and x86) — Model A full validation

## Upstream

Held on the fork while testing continues. No PRs to `modflowpy/flopy` have
been opened yet.
