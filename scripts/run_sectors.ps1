# Run one pipeline step for several sectors in turn.
# Usage: & .\scripts\run_sectors.ps1 -Step build_landsat_composites -Sectors foggia,bat,brindisi,lecce,taranto [-Extra "--source sentinel2"]
param(
    [Parameter(Mandatory = $true)][string]$Step,
    [Parameter(Mandatory = $true)][string[]]$Sectors,
    [string]$Extra = ""
)
$conda = "conda"  # or the full path to conda.exe
foreach ($s in $Sectors) {
    Write-Output "===== $Step $s"
    $args = @("run", "--no-capture-output", "-n", "coastal-erosion", "python", "-u", "scripts/$Step.py", "--config", "config/$s.yaml")
    if ($Extra) { $args += $Extra.Split(" ") }
    & $conda @args
}
Write-Output "ALL DONE"
