# Reference data provenance

Nothing in this directory is redistributed by this repository. `data/raw/` is
gitignored. Download each item from the source listed below into `data/raw/` and
compare the digest in `sha256sums.txt`; the case builders under `scripts/` read
from there.

Fetched: 2026-09-03.

## Parameterized periodic hills database

- Source: https://github.com/xiaoh/para-database-for-PIML
- Licence: **No licence file is present in the repository.** Treated as: downloaded by the user, never redistributed by this project, cited to the 2020 Computers and Fluids paper that describes the dataset.
- Notes: Ships six OpenFOAM cases (alpha 0.5, 0.8, 1.0, 1.0 refined, 1.2, 1.5), each 14751 cells with the reference mean velocity and Reynolds stress already interpolated onto the RANS mesh, so cell indices correspond one to one and the observation operator introduces no interpolation error. Also ships raw DNS fields and a 29-case sweep over hill spacing, neither of which this project uses.

## NASA Langley Turbulence Modeling Resource

- Source: https://turbmodels.larc.nasa.gov/
- Licence: United States Government work, publicly available.
- Notes: Provides two distinct things that must not be conflated. The CFL3D Spalart-Allmaras solutions are the target for VERIFICATION, that is, confirming our implementation of the model matches the community reference implementation. The experimental data is the target for VALIDATION, that is, the model-form error this project is correcting. Also hosts the Reynolds 10595 periodic hill LES field.

## Files used

Directory entries are hashed by walking the tree in sorted order and hashing each
file's relative path and contents, so the digest covers the whole case.

| label | path under `data/raw/` | size | sha256 | what it is |
|---|---|---|---|---|
| `hills-case-0p5` | `para-database-for-PIML/pehill-5-cases-OpenFOAM/case_0p5` | 7.4 MB | `52c69eef61baa3f8...` | OpenFOAM case, hill slope alpha 0.5, with reference fields UDNS and TauDNS on the RANS mesh |
| `hills-case-0p8` | `para-database-for-PIML/pehill-5-cases-OpenFOAM/case_0p8` | 7.4 MB | `071a15a1a518624f...` | OpenFOAM case, hill slope alpha 0.8 |
| `hills-case-1p0` | `para-database-for-PIML/pehill-5-cases-OpenFOAM/case_1p0` | 7.4 MB | `f7001d9a86c15c45...` | OpenFOAM case, hill slope alpha 1.0, the baseline geometry |
| `hills-case-1p2` | `para-database-for-PIML/pehill-5-cases-OpenFOAM/case_1p2` | 8.4 MB | `77b608729fc387ac...` | OpenFOAM case, hill slope alpha 1.2 |
| `hills-case-1p5` | `para-database-for-PIML/pehill-5-cases-OpenFOAM/case_1p5` | 7.4 MB | `75dfbc6fdcdb273f...` | OpenFOAM case, hill slope alpha 1.5 |
| `tmr-backstep-grid-l3` | `tmr/backstep_grids/backstep5_3levdn.p2dfmt` | 976.3 KB | `dbfcbea3f8150073...` | NASA TMR backward-facing step grid, level 3 |
| `tmr-backstep-grid-l2` | `tmr/backstep_grids/backstep5_2levdn.p2dfmt` | 3.8 MB | `b456a6c584a35beb...` | NASA TMR backward-facing step grid, level 2, for the grid sensitivity check |
| `tmr-backstep-cf-sa` | `tmr/backstep_validation/backstep_cfl3d_cf_sa.dat` | 41.2 KB | `4000d6ac84ac426a...` | CFL3D Spalart-Allmaras skin friction, the verification target |
| `tmr-backstep-cp-sa` | `tmr/backstep_validation/backstep_cfl3d_cp_sa.dat` | 29.1 KB | `0a640d95bb4313d9...` | CFL3D Spalart-Allmaras pressure coefficient |
| `tmr-backstep-vel-sa` | `tmr/backstep_validation/backstep_cfl3d_vel_sa.dat` | 98.9 KB | `db4a900e0ac7a75d...` | CFL3D Spalart-Allmaras velocity profiles |
| `tmr-backstep-uv-sa` | `tmr/backstep_validation/backstep_cfl3d_uv_sa.dat` | 99.9 KB | `da7a19b8b9cd9f9c...` | CFL3D Spalart-Allmaras Reynolds shear stress profiles |
| `tmr-backstep-cf-exp` | `tmr/backstep_validation/cf.exp.dat` | 592.0 B | `cd9b6434b7956bc5...` | Experimental skin friction, the physical reference |
| `tmr-backstep-cp-exp` | `tmr/backstep_validation/cp.expnew.dat` | 2.0 KB | `2b3ec9f8d8025b95...` | Experimental pressure coefficient |
| `tmr-backstep-profiles-exp` | `tmr/backstep_validation/profiles.exp.dat` | 10.1 KB | `23e8b44db52bfc36...` | Experimental velocity profiles |
| `tmr-flatplate-grid` | `tmr/flatplate_grids/flatplate_clust2_2levelsdown_137x97.p2dfmt` | 631.6 KB | `55ae965f2151e564...` | NASA TMR flat plate grid, 137 by 97 |
| `tmr-flatplate-cf-sa` | `tmr/flatplate_sa/cf_incomp_results_sa.dat` | 670.0 B | `23dbf72d3a8396b1...` | TMR Spalart-Allmaras skin friction on the flat plate, the implementation verification target |
| `tmr-flatplate-cf-plate` | `tmr/flatplate_sa/cf_plate.dat` | 42.8 KB | `f2995d18cb4f5d60...` | TMR flat plate skin friction distribution |
| `ph10595-les-field` | `tmr/ph10595_les/hill_LES_avgresults.dat` | 5.1 MB | `d97d6f09f077c99b...` | Long-time-averaged LES of the periodic hill at Reynolds 10595, full field, 196 by 128, Tecplot block format |
| `ph10595-les-grid` | `tmr/ph10595_les/hill_grid.dat` | 754.7 KB | `a7178cc0366a3090...` | Grid for the Reynolds 10595 LES field |
| `ph10595-les-cf` | `tmr/ph10595_les/hill_LES_cf_digitized.dat` | 1.8 KB | `cbdf847fc9941aef...` | Digitized skin friction for the Reynolds 10595 case |

Full digests are in `sha256sums.txt`.

## What is deliberately not used

- The raw DNS fields on their own fine meshes. The dataset already provides the
  reference interpolated onto the RANS meshes, which is what the inversion needs,
  and re-interpolating would add an error source for no gain.
- The 29-case sweep over hill spacing. It was held in reserve as a fallback test
  case in place of the Reynolds extrapolation, which is no longer needed because
  the Reynolds 10595 LES field was obtained.
- The `case_1p0_refined` case, kept available for a grid sensitivity check.
