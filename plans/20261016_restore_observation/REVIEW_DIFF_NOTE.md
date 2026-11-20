# C006 route diff normalization note

The immutable snapshot RUN_ROUTE.diff includes newline-only noise from comparing raw Git CRLF bytes with universal-newline text. It is retained unchanged. The following normalized line comparison is independently asserted to be exactly one addition; current source SHA matches the immutable manifest. No other logical run.ps1 lines differ from the verified backup base.

```diff
--- 77eb82ab401b51ce2dcca518a5bd1fac27a939b5:scripts/run.ps1
+++ scripts/run.ps1
@@ -61,6 +61,7 @@
   $Allowed += 'research.partial_recovery_eval'
   $Allowed += 'research.action_segment_probe'
   $Allowed += 'research.multiroot_correction'
+  $Allowed += 'research.restore_observation'
   if ($Module -notin $Allowed) { throw "Unsupported FTE module: $Module" }
   & $PythonExe -u -B -m $Module @($Rest | Select-Object -Skip 1)
 } elseif ($Command -eq "teacher-state-effect") {
```
