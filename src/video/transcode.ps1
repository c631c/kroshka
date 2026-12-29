# Windows PowerShell 5.1 projects the built-in Windows Runtime media APIs.
# No filenames are interpolated into this script.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$storage = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$encodingProfile = [Windows.Media.MediaProperties.MediaEncodingProfile, Windows.Media, ContentType=WindowsRuntime]
$prepared = [Windows.Media.Transcoding.PrepareTranscodeResult, Windows.Media, ContentType=WindowsRuntime]
$transcoder = [Windows.Media.Transcoding.MediaTranscoder, Windows.Media, ContentType=WindowsRuntime]::new()
$methods = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Length -eq 1
}

function Wait-MediaOperation($operation, [Type]$resultType) {
    $method = $methods | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' }
    $task = $method.MakeGenericMethod($resultType).Invoke($null, @($operation))
    return $task.GetAwaiter().GetResult()
}

$source = Wait-MediaOperation ($storage::GetFileFromPathAsync($env:KROSHKA_INPUT)) $storage
$dest = Wait-MediaOperation ($storage::GetFileFromPathAsync($env:KROSHKA_OUTPUT)) $storage
$original = Wait-MediaOperation ($encodingProfile::CreateFromFileAsync($source)) $encodingProfile
$target = $encodingProfile::CreateMp4([Windows.Media.MediaProperties.VideoEncodingQuality, Windows.Media, ContentType=WindowsRuntime]::HD720p)
$video = $target.Video
$video.Width = [uint32]$env:KROSHKA_WIDTH
$video.Height = [uint32]$env:KROSHKA_HEIGHT
$rate = $original.Video.FrameRate
if ($rate.Denominator -gt 0 -and $rate.Numerator -gt 0) {
    $video.FrameRate.Numerator = $rate.Numerator
    $video.FrameRate.Denominator = $rate.Denominator
}
$video.Bitrate = [uint32]$env:KROSHKA_VIDEO_BPS
if ($null -eq $original.Audio) {
    $target.Audio = $null
    $audioRate = 0
} else {
    $audioRate = [uint32]$env:KROSHKA_AUDIO_BPS
    $target.Audio.Bitrate = $audioRate
}

$transcoder.HardwareAccelerationEnabled = $true
$transcoder.AlwaysReencode = $true
$plan = Wait-MediaOperation ($transcoder.PrepareFileTranscodeAsync($source, $dest, $target)) $prepared
if (-not $plan.CanTranscode) { throw $plan.FailureReason }
$action = $plan.TranscodeAsync()
$method = $methods | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncActionWithProgress`1' }
$task = $method.MakeGenericMethod([double]).Invoke($null, @($action))
# Estimate progress from bytes until the encoder finishes writing the MP4 index.
while (-not $task.Wait(250)) {
    $bytes = (Get-Item -LiteralPath $env:KROSHKA_OUTPUT).Length
    $us = $bytes * 8000000.0 / ($video.Bitrate + $audioRate)
    [Console]::WriteLine('out_time_us=' + [int64]$us)
}
$task.GetAwaiter().GetResult()
