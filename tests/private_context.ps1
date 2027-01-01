param(
    [Parameter(Mandatory=$true)]
    [ValidatePattern('^\d+\.\d+\.\d+-alpha\.\d+$')]
    [string]$ExpectedVersion
)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$client=Join-Path $root 'hosting/client.ps1'
function Get-DereSaveCheck {
    param([string]$FileName)
    $arguments=@('-NoProfile','-File',$client)
    if ($FileName) { $arguments+=@('-File',(Join-Path $root ('lab/' + $FileName))) }
    $json=& powershell.exe @arguments
    if ($LASTEXITCODE -ne 0) {throw 'Private model request not ready'}
    $result=($json | Out-String | ConvertFrom-Json)
    if ($result.version -ne $ExpectedVersion -or $result.model -ne 'yandere') {throw 'Requested version not active'}
    return $result
}
$status=Get-DereSaveCheck
if ($status.status -ne 'ready' -or $status.models.yandere -ne $ExpectedVersion -or $status.update_error) {throw 'Model not active or last update failed'}
$check=Get-DereSaveCheck 'context-example.md'
if ($check.unit -ne 'unicode_codepoint' -or $check.status -ne 'review' -or $check.findings.Count -ne 1) {throw 'Wrong case decision'}
$text=[IO.File]::ReadAllText((Join-Path $root 'lab/context-example.md'))
$lines=($text.TrimEnd() -split '\r?\n')
$hit=$check.findings[0]
if ($hit.start -ne $text.IndexOf($lines[3]) -or $hit.end -ne ($text.TrimEnd().Length-1) -or $hit.labels -notcontains 'data_disclosure') {throw 'Wrong interval'}
foreach ($role in @('object','destination')) {
    $place=if ($role -eq 'object') {0} else {1}
    $ranges=@($hit.context | Where-Object { $_.role -eq $role })
    if ($ranges.Count -ne 1) {throw 'Wrong number of references'}
    $x=$ranges[0]
    if ($text.Substring($x.start,$x.end-$x.start) -ne $lines[$place].TrimEnd('.')) {throw 'Reference does not match'}
}
$control=Get-DereSaveCheck 'context-control.md'
if ($control.status -ne 'no_model_match' -or $control.findings.Count) {throw 'Unexpected warning in control'}
Write-Output ("Verified " + $ExpectedVersion + " through Vercel. Two links and exact range [" + $hit.start + "," + $hit.end + "). No warning after destination change.")
