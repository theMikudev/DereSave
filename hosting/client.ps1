[CmdletBinding(DefaultParameterSetName='Status')]
param(
    [Parameter(Mandatory=$true, ParameterSetName='Scan')][string]$File,
    [Parameter(ParameterSetName='Scan')][string]$Purpose,
    [Parameter(ParameterSetName='Scan')][string]$Model,
    [Parameter(Mandatory=$true, ParameterSetName='Refresh')][switch]$Refresh,
    [ValidateRange(1,30)][int]$Attempts=1
)
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Security
$keyPath = Join-Path $env:LOCALAPPDATA 'DereSave\DERE_CLIENT_KEY.dpapi'
$secret = [Security.Cryptography.ProtectedData]::Unprotect([IO.File]::ReadAllBytes($keyPath),$null,[Security.Cryptography.DataProtectionScope]::CurrentUser)
$key = [BitConverter]::ToString($secret).Replace('-','').ToLowerInvariant()
$headers = @{ Authorization="Bearer $key"; Accept='application/json' }
$uri = 'https://deresave-ai.vercel.app/api/inference'
$method = 'GET'
$body = $null
if ($Refresh) {
    $method = 'POST'
    $uri += '?refresh=1'
}
if ($File) {
    $fileInfo=Get-Item -LiteralPath $File
    if ($fileInfo.PSIsContainer -or $fileInfo.Length -gt 65536) {throw 'Expected one Unicode text file up to 64 KiB.'}
    $raw=[IO.File]::ReadAllBytes($fileInfo.FullName)
    if ($raw.Length -gt 65536) {throw 'Expected one Unicode text file up to 64 KiB.'}
    $signature=[BitConverter]::ToString($raw,0,[Math]::Min(4,$raw.Length))
    $decoder=[Text.UTF8Encoding]::new($false,$true)
    if ($signature -eq 'FF-FE-00-00') {$decoder=[Text.UTF32Encoding]::new($false,$false,$true)}
    elseif ($signature -eq '00-00-FE-FF') {$decoder=[Text.UTF32Encoding]::new($true,$false,$true)}
    elseif ($signature.StartsWith('FF-FE')) {$decoder=[Text.UnicodeEncoding]::new($false,$false,$true)}
    elseif ($signature.StartsWith('FE-FF')) {$decoder=[Text.UnicodeEncoding]::new($true,$false,$true)}
    $content=$decoder.GetString($raw)
    if ([Text.Encoding]::UTF8.GetByteCount($content) -gt 65536) {throw 'Decoded input exceeds 64 KiB.'}
    $data=@{ text=$content }
    if ($Purpose) {$data.purpose=$Purpose}
    if ($Model) {$data.model=$Model}
    $method = 'POST'
    $body = [Text.Encoding]::UTF8.GetBytes(($data | ConvertTo-Json -Compress))
}
for($n=1;$n -le $Attempts;$n++){
    try{
        $reply=Invoke-RestMethod -Uri $uri -Method $method -Body $body -Headers $headers -ContentType 'application/json' -MaximumRedirection 0 -TimeoutSec 130
        $reply | ConvertTo-Json -Depth 15
        exit 0
    }catch{
        $status=[int]$_.Exception.Response.StatusCode
        $detail=$null
        $reason=$_.ErrorDetails.Message
        if(-not $reason -and $_.Exception.Response){
            $stream=$_.Exception.Response.GetResponseStream()
            if($stream){
                $reader=[IO.StreamReader]::new($stream)
                try{$reason=$reader.ReadToEnd()}finally{$reader.Dispose()}
            }
        }
        if($reason){try{$detail=($reason|ConvertFrom-Json).error}catch{}}
        if ($detail -notin @('unauthorized','invalid_input','too_large','unknown_model','studio_not_configured','studio_access_required','loading','busy','studio_timeout','studio_unavailable','studio_not_ready')) {$detail='unavailable'}
        if ($n -lt $Attempts -and $status -in 429,503 -and $detail -in 'busy','loading','studio_not_ready') {
            Write-Host "Waiting for Studio ($detail) ..."
            Start-Sleep -Seconds 10
        }else{
            Write-Host "HTTP $status $detail"
            exit 1
        }
    }
}
