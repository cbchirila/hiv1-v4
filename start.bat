@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PY=%CD%\env4\Scripts\python.exe"
set "FIRST="
set "BACKEND="
set "DRY_RUN="
for %%A in (%*) do (
  if /i "%%~A"=="--dry-run" (
    set "DRY_RUN=1"
  ) else if not defined FIRST (
    set "FIRST=%%~A"
  ) else if not defined BACKEND (
    set "BACKEND=%%~A"
  ) else (
    goto :badargs
  )
)
if not defined FIRST set "FIRST=0.0"
if not defined BACKEND set "BACKEND=cpu"
if /i "%FIRST%"=="6.2g" set "BACKEND=gpu"
if /i "%BACKEND%"=="gpu" if "%FIRST%"=="6.2" set "FIRST=6.2g"
set "VALID="
for %%S in (0.0 1 2 3 4 5.0 5.1 5.2 5.3 5.4 6.1 6.2 6.2g 7) do if "%FIRST%"=="%%S" set "VALID=1"
if not defined VALID goto :badargs
if /i "%BACKEND%"=="cpu" goto :backend_ok
if /i "%BACKEND%"=="gpu" goto :backend_ok
goto :badargs
:backend_ok
set "PATENT_STEP=6.2"
set "PATENT_SCRIPT=step6.2_patent_novelty_pdcns.py"
if /i "%BACKEND%"=="gpu" (
  set "PATENT_STEP=6.2g"
  set "PATENT_SCRIPT=step6.2g_patent_novelty_pdcns.py"
)
if defined DRY_RUN goto :run_steps
if not exist "%PY%" (
  echo ERROR: env4 not found. Run setup_env4.bat first.
  exit /b 1
)
"%PY%" -m pip check || exit /b 1
"%PY%" step0b_verify_env4.py || exit /b 1
:run_steps
set "RUN="
if "%FIRST%"=="0.0" set "RUN=1"
call :maybe_run 0.0 "step0a_download_surechembl.py" || exit /b 1
if "%FIRST%"=="1" set "RUN=1"
call :maybe_run 1 "step1_standardization_descriptors_ro5.py" || exit /b 1
if "%FIRST%"=="2" set "RUN=1"
call :maybe_run 2 "step2_scaffolds_diversity_networks.py" || exit /b 1
if "%FIRST%"=="3" set "RUN=1"
call :maybe_run 3 "step3_chemical_space_dimensionality_reduction.py" || exit /b 1
if "%FIRST%"=="4" set "RUN=1"
call :maybe_run 4 "step4_clustering_bitbirch_isim_pac.py" || exit /b 1
if "%FIRST%"=="5.0" set "RUN=1"
call :maybe_run 5.0 "step5.0_structural_novelty_dcns_calibration.py" || exit /b 1
if "%FIRST%"=="5.1" set "RUN=1"
call :maybe_run 5.1 "step5.1_dcns_weight_sensitivity.py" || exit /b 1
if "%FIRST%"=="5.2" set "RUN=1"
call :maybe_run 5.2 "step5.2_neighbor_verification_local_density.py" || exit /b 1
if "%FIRST%"=="5.3" set "RUN=1"
call :maybe_run 5.3 "step5.3_calibration_anchor_stability.py" || exit /b 1
if "%FIRST%"=="5.4" set "RUN=1"
call :maybe_run 5.4 "step5.4_external_validation_chembl.py" || exit /b 1
if "%FIRST%"=="6.1" set "RUN=1"
call :maybe_run 6.1 "step6.1_patent_coverage_surechembl.py" || exit /b 1
if "%FIRST%"=="%PATENT_STEP%" set "RUN=1"
call :maybe_run %PATENT_STEP% "%PATENT_SCRIPT%" || exit /b 1
if "%FIRST%"=="7" set "RUN=1"
if /i "%BACKEND%"=="gpu" (
  call :maybe_run 7 "step7_dcns_ranking_patent_case_study.py" --step62 "results - step6.2g" || exit /b 1
) else (
  call :maybe_run 7 "step7_dcns_ranking_patent_case_study.py" || exit /b 1
)
if defined DRY_RUN (
  echo Dry run completed. No commands were executed.
) else (
  echo Pipeline completed.
)
exit /b 0
:maybe_run
if not defined RUN exit /b 0
if defined DRY_RUN (
  echo [PLAN] Step %1: "%~2" %3 %4
  exit /b 0
)
echo [%date% %time%] Starting Step %1
if "%~1"=="0.0" (
  "%PY%" -u "%~2"
) else (
  "%PY%" -u step0n_run_module.py --log "logs\step%~1.log" --resume-existing "%~2" %3 %4
)
if errorlevel 1 (
  echo [%date% %time%] ERROR: Step %1 stopped. Existing progress was preserved.
  exit /b 1
)
echo [%date% %time%] Completed Step %1
exit /b 0
:badargs
echo Usage: start.bat [starting step] [cpu^|gpu] [--dry-run]
exit /b 2
